# Git workflow

Only commit and push when the user explicitly requests a GitHub upload.
Review changes and staged files for secrets, data, labels, models and generated artifacts.
Include only intended source, scripts, sample configuration, documentation and tests.
For each requested upload, create and switch to a new branch from the current HEAD before committing. Use the local push date in the format `push/YYYY-MM-DD`.
Check both local branches and live branches on origin. For subsequent uploads on the same date, append the next sequence number after the highest used, starting at `-02`, then `-03`, and so on.
Use a descriptive commit message. Push only the new branch to the same name on origin. Never force push, update main, or automatically merge into main.
Verify that the new branch on origin points to the same commit as local HEAD. Report the branch name, commit SHA, GitHub branch URL, and any failure.
