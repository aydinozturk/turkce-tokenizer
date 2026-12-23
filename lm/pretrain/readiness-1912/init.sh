test "$RUNPOD_POD_ID" = "9ilaf224nz49ud" || test "$(hostname)" = "HOSTCPU"
mkdir dense-1b-ready-1912-v1
cd dense-1b-ready-1912-v1
cp -a ../web-1b-v1-1912ks/{lm,v2,orgu.py,producer.py} .
cp ../h100-first-1912/lm/pretrain/*.py lm/pretrain/
ln -s ../models models
mkdir -p data/blend data/orgu-v2
cp -a ../web-1b-v1-1912ks/data/blend/pilot data/blend/
ln -s ../../../data/orgu-v2/exclude.txt data/orgu-v2/exclude.txt
ln -s ../../../data/orgu-v2/work data/orgu-v2/work 
ln -s ../../../web-1b-v1-1912ks/data/blend/web-v1 data/blend/web-v1
ln -s ../../../web-1b-v1-1912ks/data/blend/web-extra-v1 data/blend/web-extra-v1
ls -l models/*json | cut -c 1-110 | head
ls -l data/blend/web-v1/|head -3
ls -l lm/pretrain/ | head -24
which python3.12
df -h /tmp
