#!/usr/bin/env bash
# ビルド済みの hasktorch-tools のサンプルとテストを並行に走らせ、結果をまとめる。
# 使い方：run-checks.sh <hasktorch-tools の場所> <ログを置く場所>
set -uo pipefail
cd "$1"; O=$2; mkdir -p "$O"
B=$(stack path --local-install-root)/bin; T=$PWD/$(stack path --dist-dir)/build
r(){ n=$1; shift; timeout 120 "$@" > "$O/$n.log" 2>&1; echo "$?" > "$O/$n.rc"; }
cd "$O"
for a in xor-mlp lstmSample transformerSample; do r $a "$B/$a" & done
for t in rnnTest lstmTest; do r $t "$T/$t/$t" & done
wait
bad=0
for n in xor-mlp lstmSample transformerSample rnnTest lstmTest; do
  c=$(cat "$n.rc"); echo "$n exit=$c"; [ "$c" = 0 ] || { bad=1; tail -n 5 "$n.log"; }
done
# HUnit の失敗は終了コードに出ないので、ログで数える
for t in rnnTest lstmTest; do
  echo "$t: settings=$(grep -c 'Case clear' $t.log)"
  grep -oE 'Errors: [0-9]+  Failures: [0-9]+' $t.log | sort | uniq -c
  grep -qE 'Errors: [1-9]|Failures: [1-9]' $t.log && bad=1
done
tail -n 4 xor-mlp.log
exit $bad
