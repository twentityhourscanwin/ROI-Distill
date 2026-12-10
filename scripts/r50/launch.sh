#!/usr/bin/env bash
set -euo pipefail
# 从同一仓库的固定 Git 对象部署，不切共享分支，不创建 Git 工作树。
src=$(git -C "${1:?repository required}" rev-parse --show-toplevel)
oid=${2:?immutable object required}
row=${3:?row required}
mode=${4:-full}
[[ $row =~ ^[123]$ && $oid =~ ^[0-9a-f]{40}$ ]]
case "$mode" in
  full) [[ $(git -C "$src" cat-file -t "$oid") = commit ]] ;;
  smoke) git -C "$src" cat-file -e "$oid^{tree}" ;;
  *) exit 2 ;;
esac
payload=$(mktemp -d /tmp/r50-mask-run.XXXXXXXX)
git -C "$src" archive "$oid" labeldistill configs scripts/r50 tools/train.py tools/evaluate.py README.md setup.py | tar xf - -C "$payload"
for path in data ckpts outputs; do
  test -d "$src/$path"
  ln -s "$src/$path" "$payload/$path"
done
cd "$payload"
printf 'source=%s\nobject=%s\npackage=%s\n' "$src" "$oid" "$payload"
exec bash scripts/r50/job.sh "$row" "$mode"
