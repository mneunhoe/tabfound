#!/bin/zsh
# run.sh <logname> <Rscript args...>; kills the run if swap > 12 GB
S=${0:a:h}; export SCRATCH=$S; log=$S/$1.log; shift
/usr/bin/time -l Rscript $S/repro.R "$@" > $log 2>&1 &
pid=$!
while kill -0 $pid 2>/dev/null; do
  used=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/'); 
  if (( ${used%.*} > 12000 )); then echo "WATCHDOG: swap ${used}M, killing" >> $log; pkill -P $pid; kill $pid; fi
  sleep 5
done
wait $pid
