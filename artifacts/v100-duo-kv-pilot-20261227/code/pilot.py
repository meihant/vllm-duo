"""Same configuration and batches as full passes; stop after the first 8."""
import sys,run
original=run.load
def load(p):
    data=original(p)
    return data[:8] if str(p).startswith('data/') else data
run.load=load
run.run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4:])
