import streamlit as st
import pandas as pd
import json
import io
import os
import pickle
import requests
from IPython.display import display
from PIL import Image

st.set_page_config(page_title="GenAI Data Science Assistant", layout="wide")
st.title("🤖 End-to-End Data Analytics and Machine Leaning Workflow Using Langgraph and LLM")

uploaded_file = st.file_uploader("Choose a CSV or Excel file", type=["csv", "xlsx"])
problem_statement = st.text_input("Enter your problem statment:", placeholder="If you dont have any problem statment leave empty ...",value="None")
col1,col2 = st.columns(2)
with col1:
    Mode = st.selectbox("Select the Mode Task:", options=["Data Analysis", "Data Science"],  index=0)
with col2:
    workflow = st.selectbox("Show Workflow:", options=["No","Yes"],  index=0)

fast_api_url = "http://127.0.0.1:8000"


with col1:
    class_label = st.text_input("Enter your Class label if any:", placeholder="If you dont have any Class label leave empty ...",value="None")
    # st.selectbox("Select the Mode Task", options=["Data Analysis", "Data Science"],  index=0)
with col2:
    type_class_regr = st.selectbox("Select type model:", options=["Classification","Regression"],  index=0)

if "result" not in st.session_state:
    st.session_state.result = None

if "report_path" not in st.session_state:
    st.session_state.report_path = None

if "model" not in st.session_state:
    st.session_state.model = None

if "model_path" not in st.session_state:
    st.session_state.model_path = None

#if "workflow" not in st.session_state:
#    st.session_state.workflow = workflow

if st.button("Run..."):
    if uploaded_file:
        url = f"{fast_api_url}/load_data"
        files = {
            "uploaded_file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                uploaded_file.type
            )
        }
        resp = requests.post(url=url,files=files)
        resp = resp.json()
        # resp.text
        # df = pd.DataFrame(resp)
        st.write(resp)
        state = {
            "df": resp,
            "problem_statement": problem_statement,
            "class_label": class_label,
            "data_science_or_analysis": Mode,
            "type_of_model_class_regr": type_class_regr
        }
        with st.spinner("Running Enterprise AI Analysis..."):
            result = requests.post(url=f"{fast_api_url}/run/",json=state)
        #result = result.json()
        #st.write("Status Code:", result.status_code)
        #st.write("Response Text:", result.text)
        st.write("Status Code:", result.status_code)
        # st.write("Response Text:", result.text)
        data = None
        if result.status_code == 200:
            data = result.json()
            st.write(data)
        else:
            st.error(f"API returned {result.status_code}")
        if workflow == "Yes":
            st.write(workflow)
            if os.path.exists("output.jpg"):
                img = Image.open("output.jpg")
                st.image(img, caption="LangGraph Workflow Pipeline")
            else:
                st.error("output.jpg not found")
        if data:
            st.session_state.result = data
            st.session_state.report_path = data.get(
                "report_path",""
            #  "End-to-End Automated Genareted Report.docx"
            )

            st.session_state.model_path = data.get("model_path")


if st.session_state.result is not None:

    st.success("Analysis Completed Successfully!")

    col1, col2 = st.columns(2)

    with col1:
        if st.session_state.report_path is not None:
            with open(st.session_state.report_path, "rb") as file:

                st.download_button(
                    label="📥 Download Full Word Report",
                    data=file.read(),
                    file_name=st.session_state.report_path,
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                )

    with col2:

        if st.session_state.model_path is not None:
            with open(st.session_state.model_path, "rb") as f:
                st.session_state.model = pickle.load(f)

            buffer = io.BytesIO()

            pickle.dump(
                st.session_state.model,
                buffer
            )

            buffer.seek(0)

            st.download_button(
                label="🤖 Download Trained Model",
                data=buffer,
                file_name=f"{type(st.session_state.model).__name__}.pkl",
                mime="application/octet-stream"
            )
        

        
