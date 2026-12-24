from .report import *
while True:
    status=pd.read_csv(out/'TASK_STATUS.csv').iloc[:15]
    if status.status.eq('success').all():break
    time.sleep(8)
dest=priv/'interim'
dest.mkdir(exist_ok=True)
frames=[]
for row in status.itertuples():
    data,audit=audit_task(row)
    print(row.task,audit,flush=True);frames.append(data)
df=pd.concat(frames)
a,summary=summarize(df)
summary.to_csv(dest/'summary.csv',index=False)
print('core audit done')
