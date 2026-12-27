import run,sys
from mapping import Mapper
orig=run.init
def init(*a):
    global mapper
    llm,w=orig(*a)
    mapper=Mapper(w,sys.argv[1])
    return llm,w
save=run.save
def record(path,d):
    d['mapping_cumulative']=dict(mapper.stats)
    for x in d['rows']:
        x['mapped']=mapper.mapped[x['rid']]
        x['large']-=x['mapped']
    save(path,d)
run.init=init;run.save=record
run.run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4:])
