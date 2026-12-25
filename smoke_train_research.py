"""Offline optimizer smoke of both contents; never produces research F1.

Real modules, a random one-layer RoBERTa and random ResNet152 are used.
VnCoreNLP is explicitly replaced by an identity segmenter; token IDs are
mapped into a small vocabulary. This is not pretrained validation.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import tempfile
import time

os.environ.setdefault('HF_HOME',str(Path(__file__).resolve().parent/'.cache/huggingface'))

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import PhobertTokenizer, RobertaConfig, RobertaModel

from baseline_data import ASPECTS
from consistency_learning import clean_noisy_loss
from TCVA_data import Content2Dataset
from TCVA_fusion import weak_relevance_loss
from TCVA_model import Content2Model, transfer_text_checkpoint
from linguistic_features import fit_config
from phobert_common.preprocessing.augmentation import NoiseAugmenter
from phobert_common.preprocessing.vietnamese import VietnamesePreprocessor
from run_TCVA import build_cnns, encode_batch
from text_only import TextOnlyClassifier, TextOnlyDataset


class IdentitySegmenter:
    def word_segment(self, text):
        return [text]


class SmallVocabularyTokenizer:
    def __init__(self, path):
        self.base = PhobertTokenizer.from_pretrained(path, local_files_only=True)

    def __call__(self, *args, **kwargs):
        tokens = self.base(*args, **kwargs)
        tokens['input_ids'] = [i if i < 4 else 4 + (i - 4) % 508 for i in tokens['input_ids']]
        return tokens


def verify_gradients(model):
    groups = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        if not torch.isfinite(parameter.grad).all():
            raise AssertionError('Nonfinite gradient: ' + name)
        group = name.split('.')[0]
        groups[group] = groups.get(group, 0.) + parameter.grad.abs().sum().item()
    if not groups or not any(v > 0 for v in groups.values()):
        raise AssertionError('No nonzero gradients')
    return groups


def run(output, tokenizer_path, device, steps=2):
    from PIL import Image
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    started = time.perf_counter()
    result = dict(status='running',device=str(device),steps_per_model=steps,
                  limitations=['random one-layer RoBERTa, not pretrained PhoBERT',
                               'random ResNet152 weights, frozen/eval',
                               'identity segmentation, not real VnCoreNLP',
                               'synthetic labels/images; no research F1',
                               'one image and one RoI per record; not full P40 memory validation'],models={})
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    save()
    with tempfile.TemporaryDirectory(prefix='ztx1-optimizer-smoke-') as temp:
        root = Path(temp)
        records = [dict(comment='Phòng ko sạch 😡!!! nhân viên nhiệt tình',list_img=['one.png'],
                        text_label=['Room#Negative','Service#Positive']),
                   dict(comment='Khách sạn rất đẹp 😊 nhưng phục vụ không tốt',list_img=['two.png'],
                        text_label=['Room#Positive','Service#Negative'])]
        for name, color in (('one.png',(70,100,140)),('two.png',(160,90,60))):
            Image.new('RGB',(64,64),color).save(root/name)
        (root/'roi_data.csv').write_text('file_name,x1,x2,y1,y2\none,4,52,4,52\ntwo,8,56,8,56\n',encoding='utf-8')
        tokenizer = SmallVocabularyTokenizer(tokenizer_path)
        preprocess = VietnamesePreprocessor(root/'empty-segmentation-assets',root/'cache',
                     segmenter=IdentitySegmenter(),noise_normalization='rules_v3',protect_unicode=True)
        feature_config = fit_config([r['comment'] for r in records])
        cfg = RobertaConfig(vocab_size=512,hidden_size=768,num_hidden_layers=1,num_attention_heads=12,
                            intermediate_size=128,max_position_embeddings=258,hidden_dropout_prob=0.,
                            attention_probs_dropout_prob=0.,pad_token_id=1)
        encoder_path = root/'random-text-model'
        RobertaModel(cfg).save_pretrained(encoder_path)
        sources={};metadatas={}
        for name,use_features,paired,weight in (('C0_basic',False,False,0.),('C1_normalized',False,False,0.),
                ('C2_features',True,False,0.),('C3_paired_ce',True,True,0.),('C4_enhanced',True,True,1.)):
            current_preprocess=preprocess if name!='C0_basic' else VietnamesePreprocessor(
                root/'empty-segmentation-assets',root/'cache-off',segmenter=IdentitySegmenter(),noise_normalization='off')
            fc=feature_config if use_features else None
            text = TextOnlyClassifier(encoder=RobertaModel(cfg),feature_config=fc).to(device)
            data = TextOnlyDataset(records,tokenizer,current_preprocess,
                augmenter=NoiseAugmenter(('teencode',),1,1,2026) if paired else None,
                pair_strategy='normalized_surface',feature_config=fc)
            optimizer = torch.optim.AdamW(text.parameters(),lr=3e-5)
            before = text.classifier.weight.detach().clone()
            losses=[];pairs=0;gradients={}
            for step in range(steps):
                data.set_epoch(step)
                batch = next(iter(DataLoader(data,batch_size=2)))
                batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                clean = text(batch['input_ids'],batch['attention_mask'],batch.get('linguistic_features'))
                assert clean.shape == (2,6,4)
                if paired:
                    noisy = text(batch['noisy_input_ids'],batch['noisy_attention_mask'],batch['noisy_linguistic_features'])
                    loss,terms = clean_noisy_loss(clean,noisy,batch['labels'],batch['pair_mask'],weight=weight)
                    pairs+=batch['pair_mask'].sum().item()
                    js=terms['consistency'].item()
                else:
                    loss=F.cross_entropy(clean.flatten(0,1),batch['labels'].flatten())*6
                    js=None
                loss.backward();gradients=verify_gradients(text)
                assert gradients['encoder']>0
                if fc is not None:assert gradients['enhancement']>0
                torch.nn.utils.clip_grad_norm_(text.parameters(),1.)
                optimizer.step();losses.append(dict(total=loss.item(),js=js))
            assert (not paired or pairs>0) and not torch.equal(before,text.classifier.weight)
            meta=dict(format='phobert-text-only-v3' if use_features else 'phobert-text-only-v2',
                label_field='text_label',config=cfg.to_dict(),vocab='smoke-remapped-512',merges='smoke',
                preprocessing=current_preprocess.metadata,max_length=170,aspects=ASPECTS)
            if fc is not None:meta['linguistic_features']=fc
            source=root/(name+'.pth')
            torch.save(dict(text_metadata=meta,model_state_dict=text.cpu().state_dict(),
                training_config={'consistency_learning':paired,'consistency_weight':weight},
                consistency_evidence={'pair_mask':pairs}),source)
            metadatas[name]=meta;sources[name]=source
            result['models'][name]=dict(status='passed',losses=losses,effective_pairs=pairs,gradients=gradients)
            print(name,'optimizer/gradient checks passed',flush=True)
            del optimizer,text;gc.collect();save()
        # Actual image/ROI dataset and actual ResNet152 forward, not mocked CNNs.
        cnns=build_cnns(device,pretrained=False)
        visual_data=Content2Dataset(records,tokenizer,preprocess,root,root/'roi_data.csv',1,1,
                                   feature_config=feature_config)
        encoded_batches=[encode_batch(batch,cnns,device) for batch in DataLoader(visual_data,batch_size=1)]
        assert encoded_batches[0][0].shape == (1,1,49,2048)
        assert encoded_batches[0][1].shape == (1,1,1,2048)
        assert all(not p.requires_grad and p.grad is None for net in cnns for p in net.parameters())
        del cnns;gc.collect()
        result['cnn']=dict(architecture='ResNet152 Image and RoI',pretrained=False,
                           image_shape=[1,1,49,2048],roi_shape=[1,1,1,2048],frozen=True)
        variants=[(v,v,{}) for v in ('F0','F1','F2','F3','F4','F5')]
        variants += [('F1_plain_control','F1',{}),('F5_minus_aspect','F5',{'disable_aspect':True}),
                     ('F5_minus_reliability','F5',{'disable_reliability':True})]
        for name,variant,flags in variants:
            plain=name=='F1_plain_control'
            no_features=variant=='F0' or plain
            model=Content2Model(str(encoder_path),variant,num_imgs=1,num_rois=1,
                                feature_config=None if no_features else feature_config,**flags).to(device)
            if variant!='F0':
                source_name='C1_normalized' if plain else 'C4_enhanced'
                transfer_text_checkpoint(model,sources[source_name],metadatas[source_name],'text_label',plain_control=plain)
            model.train();optimizer=torch.optim.AdamW(model.parameters(),lr=3e-5)
            before=model.legacy.classifier.weight.detach().clone() if variant in ('F0','F1') else model.classifier.weight.detach().clone()
            losses=[];donors={};start=time.perf_counter()
            for step in range(steps):
                encoded=encoded_batches[step%len(encoded_batches)]
                if no_features:encoded=encoded[:10]
                optimizer.zero_grad(set_to_none=True)
                total=0
                for aspect in range(6):
                    logits,diag=model(encoded,aspect)
                    assert logits.shape==(1,4) and torch.isfinite(logits).all()
                    loss=F.cross_entropy(logits,encoded[7][:,aspect])
                    if diag is not None:
                        rel,donors[aspect]=weak_relevance_loss(model.fusion,diag,donors.get(aspect))
                        loss=loss+.1*rel
                    # independent encoder forwards: no retain_graph necessary
                    loss.backward();total+=loss.item()
                gradients=verify_gradients(model)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step();losses.append(total)
            classifier=model.legacy.classifier if hasattr(model,'legacy') else model.classifier
            assert not torch.equal(before,classifier.weight)
            model.eval();encoded=encoded_batches[0][:10] if no_features else encoded_batches[0]
            checks={}
            with torch.no_grad():
                expected=model(encoded,0)[0].clone()
                for support in (('full','no_image','no_roi','no_visual') if variant not in ('F0','F1') else ('full',)):
                    model.support=support
                    logits,diag=model(encoded,0)
                    assert torch.isfinite(logits).all()
                    if support=='no_visual':
                        torch.testing.assert_close(logits,diag['text_logits'],rtol=0,atol=0)
                        assert diag['gates'].count_nonzero()==0
                    checks[support]='passed'
                model.support='full'
                corrupt=list(encoded);corrupt[0]=torch.zeros_like(encoded[0]);corrupt[1]=torch.zeros_like(encoded[1])
                assert torch.isfinite(model(corrupt,0)[0]).all()
                checks['zero_visual']='passed'
                swapped=list(encoded);swapped[0]=encoded_batches[1][0];swapped[1]=encoded_batches[1][1]
                assert torch.isfinite(model(swapped,0)[0]).all()
                checks['wrong_visual']='passed'
            # Serialize, perturb a real parameter, then strictly restore all weights.
            checkpoint=root/(name+'.pth');torch.save(model.state_dict(),checkpoint)
            with torch.no_grad():classifier.weight.add_(1)
            model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True),strict=True)
            with torch.no_grad():torch.testing.assert_close(model(encoded,0)[0],expected,rtol=0,atol=0)
            checks['checkpoint_roundtrip']='passed'
            if variant=='F5':
                model.fusion.modality_dropout=1.;model.train()
                with torch.no_grad():
                    _,diag=model(encoded,0)
                    assert diag['gates'].count_nonzero()==0
                checks['forced_modality_dropout']='passed'
            result['models'][name]=dict(status='passed',losses=losses,seconds=time.perf_counter()-start,
                                           gradients=gradients,checks=checks)
            print(name,'optimizer/gradients/checkpoint/support checks passed',flush=True)
            del model,optimizer,encoded,corrupt,swapped;gc.collect();save()
    result.update(status='passed',seconds=time.perf_counter()-started)
    save();return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokenizer',default='phobert-base-v2')
    parser.add_argument('--output',default='output/p40_validation/offline_optimizer_smoke.json')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--steps',type=int,default=2)
    args=parser.parse_args()
    if args.steps<1:parser.error('--steps must be positive')
    run(args.output,args.tokenizer,torch.device(args.device),args.steps)
