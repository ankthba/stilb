# summary.py : prints the summary of the test from sizes.csv. Needs only Python.
import csv, os, random, statistics as st
rows = list(csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sizes.csv'))))

def interval(v):  # 95% bootstrap interval of the mean over photographs
    r = random.Random(1); b = sorted(st.mean(r.choices(v, k=len(v))) for _ in range(20000)); return b[500], b[-501]

def line(name, key, rows):
    s = [(100 * (1 - int(r['stilb']) / int(r[key])), r['camera'], r['stored_exactly_by_camera']) for r in rows if r[key]]
    v = [x[0] for x in s]; lo, hi = interval(v); exact = [x[0] for x in s if x[2] == 'yes']
    print('%-28s %5d %6.1f   %4.1f to %4.1f %7.1f %6.1f %6.1f %8.1f   %d of %d' % (name, len(v), st.mean(v), lo, hi, st.median(v), min(v), max(v), st.mean(exact), sum(x > 0 for x in v), len(v)))

print('How much smaller the files of Stilb are, in percent')
print('%-28s %5s %6s %14s %7s %6s %6s %8s   %s' % ('compared with', 'files', 'mean', '95% interval', 'median', 'least', 'most', 'exact*', 'smaller on'))
for name, key in (('FLZ 2.2', 'flz'), ('JPEG XL 0.11.2', 'jpeg_xl'), ('RAWIC', 'rawic'), ('Vector prediction (2006)', 'vector_prediction'), ("camera's own data stream", 'camera_stream')): line(name, key, rows)
rivals = ('flz', 'jpeg_xl', 'rawic', 'vector_prediction')
best = [100 * (1 - int(r['stilb']) / min(int(r[k]) for k in rivals if r[k])) for r in rows]
print('best rival of each photo: %.1f on average, smaller on %d of %d' % (st.mean(best), sum(b > 0 for b in best), len(best)))
print('* mean over the files that the camera had stored exactly')
for how in ('sample by sample', 'by checksum', 'not yet'): print('unpacked and compared %-17s: %d' % (how, sum(r['unpacked_and_compared'] == how for r in rows)))
