import csv,collections 
with open('prediction_test_log.csv',encoding='utf-8') as f: rows=list(csv.DictReader(f, delimiter=';')) 
n=len(rows); corr=sum(int(r['correct']) for r in rows) 
print('n',n,'correct',corr,'acc',round(corr/n,4)) 
print('status',collections.Counter(r['status'] for r in rows)) 
classes=sorted(set(r['real_category'] for r in rows)) 
for c in classes: 
   s=[r for r in rows if r['real_category']==c]; a=sum(int(r['correct']) for r in s)/len(s); print('per_class',c,'n',len(s),'acc',round(a,4)) 
preds=sorted(set(r['predicted_category'] for r in rows)) 
cm={a:{b:0 for b in preds} for a in classes} 
for r in rows: cm[r['real_category']][r['predicted_category']]=cm[r['real_category']][r['predicted_category']]+1 
print('cm rows=true cols=pred') 
print(' ',' '.join(preds)) 
for a in classes: print(a,' '.join(str(cm[a][b]) for b in preds)) 
