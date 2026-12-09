#!/usr/bin/env bash
# smoke_all.sh - Wave 3 (kit v2), CPU only (safe while another job uses the GPU): unit tests + a few steps of every
# new method on the real data.   bash ~/SSL_Wave3/smoke_all.sh      (~15 min)
# Output: PASS / FAIL per item, then "SMOKE: n PASS, m FAIL". Logs: ~/SSL_Wave3/logs/smoke_*.log
set -u
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1
W3="$HOME/SSL_Wave3"; L="$W3/logs"; cd "$W3/code" || exit 1
pass=0; fail=0; failed=""
judge() { if grep -q "DONE $1" "$2" 2>/dev/null; then echo "PASS  $1"; pass=$((pass+1)); else echo "FAIL  $1  (see $2)"; fail=$((fail+1)); failed="$failed $1"; fi; }
echo "=== wave3 smoke v2 $(date '+%F %T')"
python wave3_tests.py > "$L/smoke_unit_tests.log" 2>&1; tail -1 "$L/smoke_unit_tests.log"
if grep -q "^ALL PASS" "$L/smoke_unit_tests.log"; then pass=$((pass+1)); else fail=$((fail+1)); failed="$failed unit_tests"; grep "^FAIL" "$L/smoke_unit_tests.log"; fi
for m in pimodel vat uda mixmatch remixmatch freematch softmatch; do
  rm -f "$L/smoke_cls_$m.log"
  python semisl_cls.py --method $m --ratio p10 --init scratch --tag smoke_cls_$m --smoke --device cpu --out ~/SSL_Wave3 > /dev/null 2>"$L/smoke_cls_$m.err"
  judge smoke_cls_$m "$L/smoke_cls_$m.log"
done
for m in moco swav densecl dinofix; do
  rm -f "$L/smoke_s_$m.log"
  python ssl_train_ext.py --method $m --cpu-smoke --tag smoke_s_$m > /dev/null 2>"$L/smoke_s_$m.err"
  judge smoke_s_$m "$L/smoke_s_$m.log"
done
for m in dense soft; do
  rm -f "$L/smoke_d_$m.log"; extra=""; [ $m = soft ] && extra="--tau 0.0"
  python semisl_det_v3.py --ratio p10 --init scratch --mode $m --tag smoke_d_$m --smoke --device cpu --workers 2 $extra > /dev/null 2>"$L/smoke_d_$m.err"
  judge smoke_d_$m "$L/smoke_d_$m.log"
done
echo "SMOKE: $pass PASS, $fail FAIL${failed:+ ->$failed}"
