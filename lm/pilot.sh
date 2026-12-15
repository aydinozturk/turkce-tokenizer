set -eu
for key in trend ek bpe bonur min; do
  test -s lm/cache/$key.bin
  python -u lm/fit.py "$key" --steps 2000 >lm/pilot-$key.log
done
