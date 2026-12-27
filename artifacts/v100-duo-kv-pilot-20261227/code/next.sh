# All calls inherit the same exclusive GPU lock.
refresh(){
 python report.py >>logs/report.log 2>&1 || echo "report pending $1" >>logs/warnings
}
# Optional branches leave a nonzero marker without starving the other experiment.
try_stage(){
 local name=$1;shift
 if [[ -s done/$name ]];then return 0;fi
 echo "$name">stage
 echo "$(date -Is)" "$name" "$@"
 if python -u "$@" >> "logs/$name.log" 2>&1;then
   sha256sum "$1" > "done/$name"
   return 0
 fi
 echo "$(date -Is) $name failed" >>logs/warnings
 return 1
}
refresh
try_stage gpu_B_4_512 smoke_paths.py ring B_4_512 || true
stage dev8q pilot.py D 4 4096 dev
stage pure8q pilot.py L 4 4096 dev
try_stage small_fixed quality.py B dev || true
try_stage map_fixed quality.py A dev || true
stage pilot_metrics policy.py initial
stage oracle replay.py 4 4096 oracle
refresh
stage dev run.py D 4 4096 dev dev3500
stage dev8 run.py D 2 8192 dev7500
refresh
stage select quality.py B dev dev3500 dev7500
try_stage mapping quality.py A dev || true
groups=$(python policy.py freeze)
refresh
for g in $groups;do
 script=run.py
 if [[ $g == B* ]];then
   try_stage "gpu_$g" smoke_paths.py ring "$g" || continue
   try_stage "pilot_$g" pilot.py "$g" 4 4096 dev || continue
 else
   script=mapped_run.py
 fi
 try_stage "dev_$g" "$script" "$g" 4 4096 dev dev3500 || continue
 try_stage "dev8_$g" "$script" "$g" 2 8192 dev7500 || continue
 refresh
done
keep=$(python policy.py gate)
for g in D $groups; do
 if [[ $g == D || ( $g == B* && -e done/dev8_$g ) ]]; then
   for t in 8192 4096; do try_stage "capacity_${g}_$t" capacity.py "$g" "$t" || true; done
 fi
done
# Fixed-length reference and candidate measurements, separate from natural stops.
for geometry in 2_8192 1_8192 4_4096 1_4096; do
 b=${geometry%_*}; t=${geometry#*_}
 stage "clock_D_$geometry" replay.py "$b" "$t" D
 for g in $groups;do
   if [[ -e done/dev8_$g ]];then try_stage "clock_${g}_$geometry" replay.py "$b" "$t" "$g" || true;fi
 done
 stage "clock_L_$geometry" replay.py "$b" "$t" L
 for g in D L $groups;do
   if [[ -e done/clock_${g}_$geometry ]];then try_stage "profile_${g}_$geometry" profile_intervals.py "$g" "$b" "$t" || true;fi
 done
 refresh
done
for g in D L $keep;do
 script=run.py
 if [[ $g == A* ]];then script=mapped_run.py;fi
 stage "test_$g" "$script" "$g" 4 4096 test test3500
 refresh
 stage "test8_$g" "$script" "$g" 2 8192 test7500
 refresh
done
echo complete >stage
python report.py
