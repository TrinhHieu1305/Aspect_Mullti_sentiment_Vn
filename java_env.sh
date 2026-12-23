#!/usr/bin/env bash
# Source this file, then call configure_research_java before importing jnius.
configure_research_java() {
  local research_java_home="" research_javac="" candidate
  for candidate in "${JAVA_HOME:-}" "${JDK_HOME:-}"; do
    if [[ -n "$candidate" && -x "$candidate/bin/java" && -x "$candidate/bin/javac" ]]; then
      research_java_home="$candidate"
      break
    fi
  done
  if [[ -z "$research_java_home" ]]; then
    research_javac="$(command -v javac || true)"
    if [[ -n "$research_javac" ]]; then
      research_javac="$(readlink -f "$research_javac")" || return 1
      research_java_home="$(dirname "$(dirname "$research_javac")")"
    fi
  fi
  if [[ -z "$research_java_home" ]]; then
    for candidate in /usr/lib/jvm/java-8-openjdk-amd64 /usr/lib/jvm/default-java /usr/lib/jvm/*; do
      if [[ -x "$candidate/bin/java" && -x "$candidate/bin/javac" ]]; then
        research_java_home="$candidate"
        break
      fi
    done
  fi
  if [[ -z "$research_java_home" || ! -x "$research_java_home/bin/java" || ! -x "$research_java_home/bin/javac" ]]; then
    echo 'No usable JDK found: java alone is not the javac/JDK check required by this setup.' >&2
    echo 'On Ubuntu: sudo apt-get update && sudo apt-get install -y openjdk-8-jdk-headless' >&2
    echo 'Then export JAVA_HOME=/path/to/jdk (directory containing bin/java and bin/javac).' >&2
    return 1
  fi
  export JAVA_HOME="$research_java_home"
  export JDK_HOME="$research_java_home"
  if [[ -d "$research_java_home/jre" ]]; then
    export JRE_HOME="$research_java_home/jre"
  else
    export JRE_HOME="$research_java_home"
  fi
  export PATH="$JAVA_HOME/bin:$PATH"
  echo "Java environment: JAVA_HOME=$JAVA_HOME"
  "$JAVA_HOME/bin/java" -version || return 1
  "$JAVA_HOME/bin/javac" -version || return 1
}
