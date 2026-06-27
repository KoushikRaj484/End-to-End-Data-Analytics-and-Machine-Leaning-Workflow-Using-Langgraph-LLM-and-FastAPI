from fastapi import FastAPI, Path, HTTPException, Query, File, UploadFile
import pandas as pd
from pydantic import BaseModel
from typing import List,Any,Dict
from Datascience_graph_pipeline import Graph
from IPython.display import Image, display

app = FastAPI()

class State(BaseModel):
    df: List[Dict[str, Any]]
    problem_statement: str
    class_label: str
    data_science_or_analysis: str
    type_of_model_class_regr: str

graph = Graph()
workflow = graph.app1

@app.post("/load_data")
def read_csv_data(uploaded_file: UploadFile = File(...)):
    # Read CSV using pandas
    # df = pd.read_csv(r"D:\Visual code environment\Genai-data-analysis-end-to-end\datascience_with_fastapi\Iris.csv")
    try:
        if uploaded_file.filename.lower().endswith(".csv"):
        #if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file.file)
        elif uploaded_file.filename.lower().endswith(".xlsx"):
            df = pd.read_excel(uploaded_file.file)
        else:
            raise HTTPException(
                status_code=400,
                detail="Upload a CSV or Excel file"
            )
        return df.to_dict( orient="records")
    
    except Exception as e:
        # print("ERROR:", e)
        return {"error": str(e)}

@app.post("/run")
def run_code(state: State):
    #try:
        graph_image = workflow.get_graph().draw_mermaid_png()
        with open("output.jpg", "wb") as f:
            f.write(graph_image)
        result = workflow.invoke(state)
        print("TYPE:", type(result))
        print("RESULT:", result)
        return {"report_path":result.get("report_path"),"model_path":result.get("model_path"),"graph_image":"output.jpg"}
    
    #except Exception as e:
       # print("ERROR:", e)
        #return {"error": str(e)}


#if __name__ == "__main__":
#    import uvicorn
#    uvicorn.run(app, host="0.0.0.0", port=7860)
