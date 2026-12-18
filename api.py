from fastapi import FastAPI,HTTPException
from engine import predict,pd,json,Path
app=FastAPI()
@app.get('/health')
def health():
    return {'model_loaded':Path('model.json').exists()}
@app.post('/predict')
def infer(rows:list[dict]):
    if not Path('model.json').exists(): raise HTTPException(503,'Place exported model.json beside api.py')
    if not 1<=len(rows)<=10000: raise HTTPException(422,'Provide 1 to 10000 records')
    try: return predict(pd.DataFrame(rows),json.loads(Path('model.json').read_text())).tolist()
    except (KeyError,ValueError,TypeError) as e: raise HTTPException(422,str(e))
