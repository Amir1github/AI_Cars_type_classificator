import csv,os 
old='prediction_test_log.csv.bak.20260306_211032' 
new='prediction_test_log.csv' 
m={} 
with open(old,encoding='utf-8') as f: 
   for r in csv.DictReader(f, delimiter=';'): m[os.path.basename(r['image_path']).strip()]=r['real_category'].strip() 
with open(new,encoding='utf-8') as f: rows=list(csv.DictReader(f, delimiter=';')) 
hdr=list(rows[0].keys()) 
for r in rows: 
   key=os.path.basename(r['image_path']).strip(); real=m.get(key,'unknown'); r['real_category']=real; r['correct']='1' if (real!='unknown' and r['predicted_category']==real) else '0'; upd=upd+ (1 if real!='unknown' else 0) 
with open(new,'w',newline='',encoding='utf-8') as f: 
   w=csv.DictWriter(f, fieldnames=hdr, delimiter=';'); w.writeheader(); w.writerows(rows) 
print('rows',len(rows),'updated',upd) 
