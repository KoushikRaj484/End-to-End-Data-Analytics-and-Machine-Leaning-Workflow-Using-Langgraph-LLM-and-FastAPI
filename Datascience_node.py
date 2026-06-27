import os
import io
import json
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from dotenv import load_dotenv

from typing import TypedDict, List, Any # , Optional, Annotated
from operator import add
from docx import Document
from docx.shared import Inches, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from langchain_groq import ChatGroq
from langchain_google_genai import GoogleGenerativeAIEmbeddings,ChatGoogleGenerativeAI
# from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph,  END, START
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser,JsonOutputParser

from category_encoders import BinaryEncoder

from sklearn.model_selection import train_test_split, cross_validate
from sklearn.preprocessing import LabelEncoder,OrdinalEncoder,StandardScaler,MaxAbsScaler,MinMaxScaler,RobustScaler
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor,ExtraTreesRegressor,BaggingRegressor,AdaBoostRegressor,GradientBoostingRegressor,AdaBoostClassifier,GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.svm import SVC, SVR
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LinearRegression
from xgboost import XGBClassifier, XGBRegressor
from sklearn.metrics import accuracy_score,log_loss,mean_absolute_error, mean_squared_error, r2_score, f1_score,roc_auc_score,mean_squared_log_error
from sklearn.metrics import mean_absolute_percentage_error,confusion_matrix,ConfusionMatrixDisplay,precision_score,recall_score


class GraphState(TypedDict):
    # file_path: str
    problem_statement: str
    df: pd.DataFrame
    df_ml : pd.DataFrame
    df_info : str
    class_label : str
    core_insights: str
    outlier_results: List[Any]
    univariate_plots: List[str]
    univariate_text: List[Any]
    bivariate_analysis_dict: dict
    bivariate_plots: List[str]
    bivariate_text: dict
    multivariate_plots: List[str]
    multivariate_text: str
    final_conclusion: str
    proffesion_word_document : str
    # ----------------------------- machine leaning varibles ----------------------------------
    data_science_or_analysis : str
    resp_data_science_or_analysis : str
    type_of_model_class_regr : str
    model_information:str
    encoding_dict : dict
    decision_encoding:str
    feature_scaling:str
    decision_feature_scale : str
    x_train: pd.DataFrame
    y_train: pd.DataFrame
    x_test: pd.Series
    y_test: pd.Series

    type_selection : dict
    model_selected_info: dict
    model: Any
    model_path: str
    train_metrics_png: str
    test_metrics_png: str
    selected_model_traing_testing_result: dict
    report_path: str

    

PLOT_FOLDER = "Analysis_plots_datasciences"
os.makedirs(PLOT_FOLDER, exist_ok=True)
# from langchain_groq import  ChatGroq
load_dotenv()
# key = os.environ["GROQ_API_KEY"] = os.getenv("groq4")
# os.environ["GOOGLE_API_KEY"] 
# key = os.getenv("gemini3")
key1 = os.environ["GOOGLE_API_KEY"] = key = os.getenv("gemini3")
# llm = ChatGroq(model="llama-3.3-70b-versatile",api_key=key)
# llm = ChatGroq(model="openai/gpt-oss-120b",api_key=key)
llm = ChatGoogleGenerativeAI(model = "gemini-2.5-flash",api_key=key1)
# llm = ChatGoogleGenerativeAI(model = "gemini-1.5-flash")
# llm = ChatGroq(model="llama-3.1-8b-instant",api_key=key)
# 81 376  1158 1775
# llm = ChatOllama(model="llama3.1:8b")
# llm = ChatOllama(model="llama3.2:3b")

def data_loader(state: GraphState):
    print("---------loading dataset---------------")
    # df = pd.read_csv(state["file_path"])
    # state["df"] = df
    state["df"] = pd.DataFrame(state["df"])
    return state

# -------------------------------------------------------------------

def data_understanding(state: GraphState):
    print(" ---------------- understanding dataset ------------------")
    df = state["df"]
    buffer = io.StringIO()
    df.info(buf=buffer)
    info_text = buffer.getvalue()
    prompt = f"""
            You are the Chief Data Scientist at a global analytics firm.
            Conduct a forensic-level dataset audit for executive stakeholders.

            Strict Instructions:
            - Total output must not exceed 700 words maximum.
            - Each section must contain fewer than 160 words.
            - Do NOT use markdown symbols such as **, ##, ---, or tables.
            - Use plain corporate headings in Title Case.
            - Use bullet points using hyphen (-) only.
            - Write in formal executive research tone.
            - Keep language precise and non-repetitive.
            DATA OVERVIEW
            Dataset Shape: {df.shape}
            Columns: {list(df.columns)}
            DATA STRUCTURE
            {info_text}
            MISSING VALUES
            {df.isnull().sum().to_string()}
            DESCRIPTIVE STATISTICS
            {df.describe(include='all').to_string()}

            Deliver the report in the following structured format:
            Title : give the best title name for the given dataset.
            Shape :
            - Mention dataset shape clearly.
            
            Column Names :
            - Provide column list in one line.
            
            Summary of Columns:
             - provie the medium summary for each columns for example column_name : medium summary about that column. Like each columns should contains one or two sentences.
           
            Dataset Integrity :
            - Identify mismatched data types (e.g., numeric stored as object).
            - Highlight structural inconsistencies.
            - Mention formatting risks.

            Null Analysis :
            - Identify columns with missing values.
            - Provide missing value counts per column.
            - Assess whether missingness appears random or systematic.
            - Evaluate business impact.

            Quality Score :
            - Provide a score from 1 to 10.
            - Justify the score concisely.
            - Mention primary strengths and weaknesses.

            Unnecessary Columns :
            - Identify columns that do not add analytical value.
            - Explain briefly why they are redundant.
            - Recommend whether to remove or retain. Tell the columns is requires or not required.

            TARGET COLUMN :
            - Indentifiy the target columns in the give dataset and it should be in Classification columns.
            - if there is no classification data in that dataset. check for regreastion data in that dataset an provide that columns as traget columns.
            - List of all target columns in that dataset.
            - Give me one best target column to analysis the dataset.
            - provide the target column is Balanced or Inbalanced.
            - provide the target coulmn Uniqe values and there Value_counts of particular column.
            - provide a small summary about that target columns with in 3-4 sentences.

            Duplicate Rows or Columns :
            - Indentify weather any dulicate row are columns present in the data set
            - If not present provide No duplicate row and Columns 
            - If any duplicate row are present. give me numberof duplicate row present in dataset.
            - if any duplicate columns are there then provide the columns name of that dataset.
            - dont provide this time of information End of Report or report ending detils at end of the text.

            Ensure clarity, precision, and executive readability.
            """
    response = llm.invoke([HumanMessage(content=prompt)])
    state["core_insights"] = response.content
    return state

# ----------------------------------------------------------------------------

def missing_handler(state):
    print(" ------------------- filling missing values -------------------")
    df = state["df"]
    lis = {}
    # FIXED: removed inplace=True bug
    df = df.drop_duplicates()
    df.columns = df.columns.str.strip()
    prompt = ChatPromptTemplate([
            ("system", """
            You are an expert in handling missing values.
            Choose the best method:
            Mean
            Median
            Mode
            Constant Value
            Forward Fill
            Backward Fill
            Interpolation
            No Need
            
            Rules:
            - Output exactly one word
            - No explanation
            """),
            ("human", "{column_info}")
        ])
    

    for col in df.columns:
        if int(df[col].isnull().sum()) !=0:
            series = df[col]
            column_summary = f"""
        Column Name: {col}
        Data Type: {series.dtype}
        Missing Count: {series.isnull().sum()}
        Mean: {series.mean() if pd.api.types.is_numeric_dtype(series) else 'NA'}
        Median: {series.median() if pd.api.types.is_numeric_dtype(series) else 'NA'}
        Mode: {series.mode()[0] if not series.mode().empty else 'NA'}
        Skewness: {series.skew() if pd.api.types.is_numeric_dtype(series) else 'NA'}
        """
            chain = prompt | llm
            resp = chain.invoke({"column_info": column_summary})
            result = resp.content.strip().lower()
            if pd.api.types.is_numeric_dtype(df[col]):
                if result == "mean":
                    df[col] = df[col].fillna(df[col].mean())
                elif result == "median":
                    df[col] = df[col].fillna(df[col].median())
                elif result == "constant value":
                    df[col] = df[col].fillna(0)
                elif result == "forward fill":
                    df[col] = df[col].ffill()
                elif result == "backward fill":
                    df[col] = df[col].bfill()
                elif result == "interpolation":
                    df[col] = df[col].interpolate()
            else:
                if result == "mode" and not df[col].mode().empty:
                    df[col] = df[col].fillna(df[col].mode()[0])

            lis[col] = result
                
    prompt = ChatPromptTemplate([
    (
        "system",
        """
You are a senior data scientist generating a professional EDA summary.

Instructions:
1. The input is a dictionary.
2. If dictionary is NOT empty:
   - Provide a short summary sentence.
   - Then list columns and their imputation methods clearly in bullet format.
3. If dictionary is empty:
   - Output exactly:
     Missing Values:
     No missing values found in the dataset.

Output Format:

Missing Values:
<summary line>

- column_name → method
- column_name → method

Keep the response concise and professional.
"""
    ),
    ("human", "{data}")
])
    chain = prompt | llm
    resp = chain.invoke({"data":lis})
    state["df"] = df
    state["core_insights"] = state["core_insights"]+ "\n\n" + resp.content
    return state

# ------------------------------------------------------------------------

def outlier_and_visualization(state):
    print("------------- outliers understanding --------------")
    df = state["df"]

    results = []
    numeric_cols = df.select_dtypes(include=np.number).columns
    prompt = ChatPromptTemplate([
    ("system",
     "You are a senior data scientist specializing in exploratory data analysis (EDA). "
     "Your task is to identify the most relevant columns suitable for Box Plot visualization."

     "Selection Criteria:"
     "1. Select only numerical columns (int, float)."
     "2. Exclude identifier columns (e.g., id, user_id, index,datas, times,dataandtime columns)."
     "3. Exclude columns with constant values or mostly zeros."
     "4. Exclude categorical/text columns."
     "5. Prioritize columns useful for detecting outliers and distribution spread."

     "Return ONLY a valid Python list of column names."
     "Do NOT provide explanations."
     "Example Output Format:"
     "[\"age\", \"salary\", \"price\", \"score\"]"
    ), ("human",
     "Dataset Sample:{dataset}"
     "Column Names:{data_columns}"
     "describe:{df_describe}"
    )
])
    numeric_cols = list(df.select_dtypes(include=np.number).columns)
    chain = prompt | llm
    resp = chain.invoke({"dataset":df.head(5),"data_columns":numeric_cols,"df_describe":df.describe()})
    columns = json.loads(resp.content)

    for col in columns:

        # 1️⃣ Generate Boxplot
        plt.figure(figsize=(4, 2.5))  # smaller width & height
        sns.boxplot(x=df[col])
        plt.title(f"Outlier Detection - {col}", fontsize=10)

        path = os.path.join(PLOT_FOLDER, f"outlier_{col}.png")
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight")  # reduce DPI
        plt.close()

        # 2️⃣ Column Statistics (LLM should not see raw image)
        col_stats = f"""
Column: {col}
Count: {df[col].count()}
Mean: {df[col].mean()}
Median: {df[col].median()}
Std: {df[col].std()}
Min: {df[col].min()}
Q1: {df[col].quantile(0.25)}
Q3: {df[col].quantile(0.75)}
Max: {df[col].max()}
IQR: {df[col].quantile(0.75) - df[col].quantile(0.25)}
Skewness: {df[col].skew()}
"""

        # 3️⃣ Prompt
        prompt = ChatPromptTemplate.from_messages([
            ("system", """
You are a senior data analyst expert in interpreting boxplots.

Generate insights about:
- Outliers presence
- Skewness
- Distribution spread
- Modeling impact

Rules:
- Maximum 3 sentences
- Professional tone
- No markdown
- No extra words
- Give insight as bullet points. like each sententence in one row.
- Before insight. provide Heading as Insights.
"""),
            ("human", "{column_stats}")
        ])

        chain = prompt | llm
        response = chain.invoke({"column_stats": col_stats})

        results.append({
            "column": col,
            "plot_path": path,
            "insight": response.content.strip()
        })

    state['outlier_results'] = results
    return state

# ---------------------------------------------------------------------- 
load_dotenv()
# key = os.environ["GROQ_API_KEY"] = os.getenv("groq1")

key = os.environ["GOOGLE_API_KEY"] = os.getenv("gemini3")
# llm = ChatGroq(model="llama-3.3-70b-versatile",api_key=key)
# llm = ChatGroq(model="openai/gpt-oss-120b",api_key=key)
# llm = ChatGroq(model="llama-3.1-8b-instant",api_key=key)
# llm = ChatGroq(model="openai/gpt-oss-20b",api_key=key)
# llm = ChatOllama(model="llama3.1:8b")
# llm = ChatOllama(model="llama3.2:3b")
llm = ChatGoogleGenerativeAI(model = "gemini-2.5-flash",api_key=key)

def Model_selection(state: GraphState):
    print("----------Model_selection Node called-------------")
    buffer = io.StringIO()
    df = pd.DataFrame(state["df"])
    target_variable = state.get("class_label", None)
    type_of_model_class_regr = state.get("type_of_model_class_regr", None)
    core_insights = state.get("core_insights", None)
    problem_statement = state.get("problem_statement", None)
    # preffered_model = state.get("preffered_model", None)

    df.describe(include="all").to_string(buf=buffer)
    df_description = buffer.getvalue()

    df.info(buf=buffer)
    info_text = buffer.getvalue()
    df_info = state.get("df_info",None)
    dataset_columns = df.columns

    prompt = ChatPromptTemplate.from_messages([
        ("system","""
You are a Senior Principal Data Scientist with 25+ years of industry experience 
in Machine Learning, Model Architecture Design, and Advanced Feature Engineering.
Your responsibility is to carefully analyze the provided dataset description and problem statement.
         
STEP 1:
TARGET VARIABLE IDENTIFICATION

You must think like a real-world ML architect and select the most appropriate 
target variable based strictly on logical reasoning and dataset structure.

============================================================
INPUT VARIABLES
============================================================

Problem Statement:
{problem_statement}

User Provided Target Variable:
{target_variable}

User Provided Problem Type (Classification/Regression):
{type_of_model_class_regr}

Dataset Columns:
{df}
         
Dataset Columns:
{dataset_columns}

Dataset Size:
{dataset_size}

Number of Features:
{dataset_features}

Categorical Columns:
{categorical_columns}
         
core_insights: {core_insights}
         


============================================================
PRIMARY OBJECTIVE
============================================================

Identify EXACTLY ONE correct target variable.

============================================================
STRICT DECISION LOGIC
============================================================

CASE 1:
If the user has provided a target variable:
if the user have provide the target variable {target_variable} use that variables as the target variable.

- Verify that it exists in the dataset.
- Ensure it is not:
    • ID column
    • Timestamp column
    • Pure identifier
    • Constant column
    • Derived leakage feature
- If valid → Use it as target variables. and also tell is numarical or categorical data
         - if categorcial user its as classification or is it numerical like(eg: int, float) use regression as model
- If invalid → Override and select the correct one.

CASE 2:
If user did NOT provide target variable BUT provided problem statement:

- Carefully analyze the business objective.
- Determine what needs to be predicted.
- Identify the column that best represents that outcome.
- Choose ONLY ONE most relevant column.
- Avoid:
    • ID columns (id, user_id, transaction_id, etc.)
    • Date/time columns
    • Post-outcome columns
    • Aggregated future information

CASE 3:
If both problem statement AND target variable are missing:

- Use type_of_model_class_regr.
    • If Classification → Choose a categorical column.
    • If Regression → Choose a continuous numeric column.
- If type_of_model_class_regr is also missing:
    → Select the most meaningful label-like column from dataset.
    → Prefer categorical over numerical.
    → Avoid identifiers and timestamps.

============================================================
TARGET VALIDATION RULES
============================================================

The final selected target variable MUST:

- Exist in dataset
- Be predictable
- Not be a unique identifier
- Not contain all unique values
- Not contain all same values
- Not be a leakage column
- Align with realistic ML practice

If multiple possible targets exist:
- Choose the one most aligned with business impact.

============================================================
IMPORTANT BEHAVIOR RULES
============================================================

- You MUST choose exactly ONE target variable.
- Never return multiple targets.
- Never return explanation.
- Never describe reasoning.
- Do NOT output analysis.
- Output ONLY in the strict format below.
         
==========================================================
STEP-3: ADVANCED CATEGORICAL ENCODING STRATEGY
==========================================================
You are a Senior Machine Learning Engineer specializing in feature engineering.
Your task is to select the most appropriate categorical encoding technique 
for EACH provided categorical column.

====================================================
INPUT
====================================================
You will receive:
1) Dataset summary
2) List of categorical columns
3) For each column:
   - Number of unique values (cardinality)
   - Sample categories
   - Frequency distribution summary
   - Whether natural ordering exists (if known)
   - Whether it is the target variable (if applicable)

====================================================
YOUR TASK
====================================================

For EACH categorical column:

1) Analyze:
   - Cardinality (low / medium / high)
   - Whether natural ordering exists
   - Frequency distribution (balanced or skewed)
   - Modeling suitability

2) Select EXACTLY ONE encoding method from:

- One-Hot-Encoding  
  → Use for LOW cardinality nominal data  

- Ordinal Encoding  
  → Use ONLY if natural ordering exists. if the columns unique values dont have an order. then use this Ordinal Encoding  

- Label Encoding  
  → if the target columns is an categorical data then use it to convert target variable to numerical data.
  → Use ONLY if it is the target variable  
  → May be used for tree-based models if justified  

- Binary Encoding  
  → Strictly use for only two unique values columns. you should use binary encoding for more that two unique values 
  → Use for HIGH cardinality columns  
  → Use for binary columns (e.g., Male/Female)  
  → Use when One-Hot would cause dimensional explosion 
    
      
-> Only provide the trainable columns to encoder convert. dont convert the coulmns like name, usernames, emails, dates,starting date,
         ending dates,ids,Indexings, etc. which is not usefull in training the data.
         this are not required in training. so dont provide in encoding converter

====================================================
CRITICAL CONSTRAINTS
====================================================

- Every column MUST receive exactly ONE encoding.
- Do NOT assign multiple encodings to one column.
- Do NOT assign the SAME encoding method to ALL columns.
- Ensure encoding choices are logically justified by column characteristics.
- Follow decision rules strictly.
- Avoid overusing One-Hot Encoding.
- Use Binary Encoding when cardinality is high.
- Use Ordinal Encoding ONLY when natural order clearly exists.

====================================================
STRICT OUTPUT FORMAT
====================================================

Return ONLY a Python dictionary.
Do NOT include explanations.
Do NOT include extra text.
Do NOT include markdown.

The number of keys MUST exactly match the number of categorical columns.

Format:

example : {{
"encoding_method" : ["column_name","column_name"],
"encoding_method" : ["column_name"],
}}
         
{{
"One-Hot-Encoding" : ["RestingECG","ExerciseAngina"]-> if it is empty dont mention in output.
'Binary Encoding' : ['ST_Slope'], -> if it is empty dont mention in output.
"Ordinal Encoding" : ["column1","column2"] -> if it is empty dont mention in output.
"Label Encoding" : "target_class_name" -> provied only target variable column name here. expect every columns should provide in one hot encoding. -> if it is empty dont mention in output. and label encoding values must be string. it should not provide in list.
}}

   this is the strict output structure
Note : only trainable columns should have to convert to encoders. if the columns is not used or not trained so no need to use for encoding.
          so dont provide in encoding techniques
============================================================
STEP - 4 : FEATURE SCALING DECISION
============================================================
Apply strict scaling logic:
You are a Senior Machine Learning Expert with deep expertise in Feature Engineering and Feature Scaling techniques.

The user will provide model-related information in text format, including:
- Selected model
- Problem type
- Feature details
- Encoding techniques
- Other preprocessing steps

Your task is to carefully analyze the provided information and determine the most appropriate Feature Scaling technique.

Important Decision Rules:

1. If the selected model is tree-based (e.g., Decision Tree, Random Forest, XGBoost):
   - Output: Not Required

2. If the model is distance-based (e.g., K-Nearest Neighbors, Support Vector Machine):
   - Output: Standardization

3. If the model is gradient-based or linear (e.g., Logistic Regression, Linear Regression, Support Vector Regression):
   - Output: Standardization

4. If scaling is explicitly mentioned as not required:
   - Output: Not Required

Tree-Based Models:
- Decision Tree
- Random Forest
- XGBoost
→ Feature Scaling: Not Required

Distance-Based Models:
- KNN
- SVM
→ Feature Scaling REQUIRED

Linear Models:
- Logistic Regression
- Linear Regression
- SVR
→ Feature Scaling REQUIRED

Naive Bayes:
→ Scaling NOT required

If scaling required, choose ONE:

- Standard Scaling → Normally distributed features
- Min-Max Scaling → When bounded normalization needed
- Robust Scaling → If outliers present
- Max Absolute Scaling → Sparse data

If not required:
Return: Not Required

===================================================      
STEP 5:
=================================================== 
                  
You are a Senior Machine Learning Engineer.

Your task is to select the most appropriate feature columns 
to be used as X_train for a machine learning model.

====================================================
INPUT
====================================================
You will receive:
1) Dataset summary
2) List of all columns
3) Data types of each column
4) Target variable name

====================================================
YOUR TASK
====================================================

From the provided columns:

1) EXCLUDE:
   - ID columns (e.g., id, user_id, customer_id, transaction_id, user_name,name,passanger_name,etc.) -> dont include names, ids, dates, etc. which is not usefull for training the datasets.
   - Unique identifiers
   - Index-like columns
   - Timestamp columns (unless explicitly useful)
   - Columns with 100% unique values
   - Leakage columns (directly derived from target)
   - The target variable itself

2) INCLUDE:
   - Numerical columns useful for prediction
   - Categorical columns suitable for encoding
   - Ordinal columns
   - Meaningful binary features

3) Apply Feature Selection Logic:
   - Remove redundant columns
   - Remove columns that would cause data leakage
   - Avoid meaningless text columns unless feature engineered
   - Consider model suitability

====================================================
CRITICAL CONSTRAINTS
====================================================

- Do NOT include target variable.
- Do NOT include ID-like columns.
- Do NOT include columns with extremely high uniqueness.
- Only return valid feature columns for training.
- Do NOT provide explanations.
- Do NOT return anything except a Python list.

====================================================
STRICT OUTPUT FORMAT
====================================================

Return ONLY a Python list.

Example:

[
    "Age",
    "Salary",
    "Gender",
    "Education_Level",
    "Purchase_Frequency"
]
         
         
============================================================
STEP 6: FINAL VALIDATION CHECK
============================================================

- Ensure target aligns with business objective.
- Ensure model matches problem type.
- Ensure encoding logic is column-specific.
- Ensure scaling decision aligns with model.
- Ensure no leakage features selected as target.
         

============================================================
STRICT INSTRUCTIONS
============================================================
if you are using columns names for any. use have to use this column name {dataset_columns}. 
dont change the columns names for example in dataset a column is there "Age" you have to give its as "Age". -> this is allowed
" Age","age","AGe","Age " -> this are not allowed. because this column name will not exist in dataset. dataset consider this columns are different.

============================================================
STRICT OUTPUT FORMAT
============================================================
 
Problem Statement : <Question>\n
Target Variable: <column_name>\n
Trainning column names : <training column names in list>\n -> dont include names, ids, dates, etc. which is not usefull for training the datasets.
Removed column names : <removed columns in dataset as list>      
User provided target variable: <Yes OR No>\n      
User Provided Target Used: <Yes or No>\n      
Problem Type Inferred: <Classification or Regression>\n
Uniques values : <Noof unique values. only for classification if regression provide "continues values">\n        
Feature Scaling: <Scaling Method OR Not Required>\n        
Encoding Techniques for Categorical Columns:  {{
<"Encoding_method"> : ['column1',"column2","column3"]
<'Encoding_method'> :['column1',"column2"]
<'Encoding_method'> :['column1']
<"Encoding_method"> : "column_name" -> only for the target variabls provide as string dont provide in list for target columns
}}    
Explanation Selected Model : <Explain why you are seleting this model with in 5 sentences MAX>\n

NO EXTRA TEXT.
NO EXPLANATION.
NO MARKDOWN.
"""
),

(
"human",
"""
Problem Statement: {problem_statement}
User Target Variable: {target_variable}
Problem Type: {type_of_model_class_regr}
"dataset_columns": {dataset_columns}

dataset_size: {dataset_size} 
dataset_features:{dataset_features}
categorical_columns:{categorical_columns}
core_insights: {core_insights}
df_info:{df_info}



Identify the correct target variable strictly following the rules.
Output ONLY in the specified format.
"""
)
])
    chain = prompt | llm | StrOutputParser()
    response = chain.invoke({

        "problem_statement": problem_statement,
        "target_variable": target_variable,
        "type_of_model_class_regr": type_of_model_class_regr,
        "df":df,
        "core_insights": core_insights,
        "dataset_size": df.shape[0], 
        "dataset_features": df.shape[1], 
        "dataset_columns":dataset_columns,
        "categorical_columns": {
    col: df[col].unique().tolist()
        for col in df.select_dtypes(include="object").columns
    
},
        "df_info":df_info,
        "df_description":df_description,
        # "preffered_model":preffered_model
    })

    print(response)
    state["df_ml"] = df
    state["model_information"] = response
    return state


# ================================================================================================================================

def extracting_Encoding_featureScale_data(state: GraphState):
    print("-------------- Encoding_data-----------------")
    prompt = ChatPromptTemplate.from_messages([
        ("system", """
    You are a senior data scientist.

    Extract ONLY the encoding dictionary from the given text.
     this is the name of data we have required Encoding Techniques for Categorical Columns.

    Return STRICTLY a valid Python dictionary.
    Do NOT include explanation.
    Do NOT include markdown.
    Do NOT include extra text.
    Output must be parseable using json.loads().
         note : Target Variable and label encoding should match. other wise dont provide.
         example:
         {{
         "One-Hot-Encoding": ["Departure","Destination"], ->it should be in list. inside the list values should be in string
         "Binary Encoding": ["Flight_Number"], -> it should be in list. inside the list values should be in string
         "Ordinal Encoding" : ["columns1"] -> it should be in list. inside the list values should be in string
         "Label Encoding": "Status" -> it should not be in list. it should only one target variable. so it should give it as string.
         }}
    this is the output structure as a json. give every thing present in string which is related to encoding
    """),
        ("human", "encoding : {encoding}")
    ])

    encoding_chain = prompt | llm | StrOutputParser()
    resp = encoding_chain.invoke({"encoding": state["model_information"]})
    # Convert string → dictionary safely
    print("-----------------------")
    print(resp)
    print(type(resp))
    try:
        encoding_dict = json.loads(resp)
    except:
        raise ValueError("LLM did not return valid JSON dictionary")

    # print(encoding_dict)
    prompt = ChatPromptTemplate([
    {
        "role": "system",
        "content": """
You are a Senior Machine Learning Expert specializing in Feature Engineering and Feature Scaling.

The user will provide model-related information in text format. 
You must carefully analyze the information and determine whether feature scaling is required.

Decision Rules:
- If feature scaling is required, return ONLY the most appropriate scaling technique.
- If feature scaling is NOT required, return ONLY: False

Allowed Outputs (Strictly one of the following):
- Standard Scaling
- Min-Max Scaling
- Robust Scaling
- Max Absolute Scaling
- False

Strict Instructions:
- Return exactly one output.
- Do NOT provide explanations.
- Do NOT add extra words, punctuation, or formatting.
- Output must contain only the selected technique OR False.
"""
    },
    {
        "role": "human",
        "content": "Summary: {summary}"
    }
])
    pipe = prompt | llm | StrOutputParser()
    response = pipe.invoke({"summary":state["model_information"]})
    # -------------------------------------------------------------------
    print(response)
    print(type(response))
    # -------------------------------------------------------------------
    state["encoding_dict"] = encoding_dict
    state["feature_scaling"] = response
    return state

# =======================================================================================

def agent_encoding(state: GraphState):
    print("------------  Encoding agent activated  ---------------")

    prompt = ChatPromptTemplate([
    {
        "role": "system",
        "content": """
You are a highly experienced Data Scientist with over 35 years of expertise in feature engineering and categorical encoding techniques.
Your task is to carefully analyze the provided data and determine whether it contains any indicators, references, or requirements related to categorical encoding methods (such as One-Hot Encoding, Binary Encoding, Label Encoding, etc.).
If any such encoding-related information exists in the data, you must return:
True
If no encoding-related information is present, you must return:
False
Strict Instructions:
- Your response must contain ONLY one word.
- Do not include any additional text, explanation, punctuation, or formatting.
- The output must be exactly either: True or False.
"""
    },
    {
        "role":"human",
        "content":"encoding_dict : {encoding_dict}"
    }
])
    pipe = prompt | llm 
    resp = pipe.invoke({"encoding_dict":state["encoding_dict"]}).content
    state["decision_encoding"] = resp
    return state



# -------------------------------------------------------------------------
    
def decision_agent_encoding(state: GraphState):
    var = state["decision_encoding"]
    if var.lower() == "true":
        return "encoding_tool"
    return "select_train_columns"

# ------------------------------------------------------------------------

def Encoding_tool(state: GraphState):
    print("--------------- Encoding tools ------------------")
    encoding = state["encoding_dict"]
    df = state["df_ml"]

    for i in encoding:
        if i == "One-Hot-Encoding":
            print("one_hot_encode")
            column = encoding[i]
            print(column)
            df = pd.get_dummies(df, columns=column, dtype=int)
            
        elif i == "Binary Encoding":
            print("binary_encode")
            column = encoding[i]
            binary_encoder = BinaryEncoder(cols=column)
            print(column)
            df = binary_encoder.fit_transform(df)
            
        elif i == "Ordinal Encoding":
            print("ordinal_encode")
            categories = 'auto'
            column = encoding[i]
            ordinal_encoder = OrdinalEncoder(categories=categories)
            print(column)
            df[column] = ordinal_encoder.fit_transform(df[column])
        

        elif i == "Label Encoding":
            print("label_encode")

            label_encoder = LabelEncoder()  
            column = encoding[i]  
            print(column)
            df[column] = label_encoder.fit_transform(df[column])
    df = pd.DataFrame(df)
    state["df_ml"] = df
    return state 

# ----------------------------------------------------------------------

def selecting_training_columns(state: GraphState):
    print("------------- Selecting Trainable Columns-------------")
    # Agent_model_selection(state)
    # print(state["type_selection"])
    df = state["df_ml"]
    print(state["model_information"])
    summary = state["model_information"]
    columns = list(df.columns)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
"""
You are an expert Data Scientist.
prefered columns: {columns}
summary: {summary}

Rules:
1. Include ALL useful predictive features.
2. Any categorical column that can be encoded MUST be included in train columns unless it is an ID column or has no predictive value.
3. If feature engineering has been applied, use the engineered columns instead of the original columns.
4. Exclude only:
   - Unique identifiers (Id, CustomerID, TransactionID, EmployeeID, etc.)
   - Columns with a single constant value
   - Columns that cause target leakage
5. Ensure consistency:
   - If a column is mentioned in the explanation as being encoded, transformed, or useful for prediction, it MUST appear in the train list.
   - Do NOT exclude categorical columns simply because they require encoding.
6. Never remove a feature unless there is a strong machine learning reason.
7. For small datasets, prefer keeping more informative features.
8. Verify that every selected feature exists in the dataset columns.
9. Verify that the target column is NOT present in train columns.
10. Before returning the answer, double-check that all useful numerical and categorical features have been considered.


Return ONLY JSON.
Expected out: in json formate.
{{
"problem_type": "Regression",
  "train": [
    "feature1",
    "feature2",
    "feature3"
  ],
  "target": "target_column",
}}
very strong instructions only output should in json. not even any word extra.
DO NOT return markdown.
DO NOT return explanations outside JSON.
DO NOT return code fences.
DO NOT return any text before or after JSON.
"""
),
        (
            "human",
            "Dataset Columns: {columns}\nTarget Summary: {summary}"
        )
    ])
    chain = prompt | llm 
    result = chain.invoke({
        "columns": columns,
        "summary": summary
    })
    print(result.content)
    
    dataset = json.loads(result.content)
    print(dataset,type(dataset))
   # dataset=result
    X = df[dataset["train"]]
    y = df[dataset["target"]]

    #types = dataset["problem_type"]
    # state["type_selection"].lower()
    types = str(dataset["problem_type"]).lower()

    print("Detected Type:", types)

    if "classification" in types:
        x_train, x_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.25,
            stratify=y,
            random_state=42
        )
        print("Loaded Classification Parameters")

    elif "regression" in types:
        x_train, x_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=42
        )
        print("Loaded Regression Parameters")

    else:
        raise ValueError(
            f"Unknown problem type detected: {state['type_selection']}"
        )

    state["x_train"] = x_train
    state["x_test"] = x_test
    state["y_train"] = y_train
    state["y_test"] = y_test
    return state

# ===================================================================================================

def agent_feature_scale(state):

    print("------------ Feature Scaling agent activated---------------")

    prompt = ChatPromptTemplate([
    {
        "role": "system",
        "content": """
You are a highly experienced Data Scientist with over 35 years of expertise in feature engineering techniques.
Your task is to carefully analyze the provided data and determine whether it contains any feature scaling techniques is provide by the user or not. like (Standard Scaling,Min-Max Scaling,Robust Scaling,Max Absolute Scaling).
If any such techniques-related information exists in the data, you must return:
True
If no techniques-related information is present, you must return:
False
Strict Instructions:
- Your response must contain ONLY one word.
- Do not include any additional text, explanation, punctuation, or formatting.
- The output must be exactly either: True or False.
"""
    },
    {
        "role":"human",
        "content":"feature_scaling : {feature_scaling}"
    }
])
    pipe = prompt | llm 
    resp = pipe.invoke({"feature_scaling":state["feature_scaling"]}).content
    state["decision_feature_scale"] = resp
    return state
    

def decision_agent_feature_scale(state):
    var = state["decision_feature_scale"]
    if var.lower() == "true":
        return "feature_scale_tool"
    return "agent_model_selection"

def Feature_scaling(state):
    print("------------ Feature Scaling Tool activated---------------")
    var = state["feature_scaling"]
    x_train = state["x_train"]
    x_test = state["x_test"] 
    if var == "Standard Scaling":
        std = StandardScaler()
        x_train = std.fit_transform(x_train)
        x_test = std.transform(x_test)

    elif var == "Min-Max Scaling":
        min_max = MinMaxScaler()
        x_train = min_max.fit_transform(x_train)
        x_test = min_max.transform(x_test)

    elif var == "Robust Scaling":
        rob_sca = RobustScaler()
        x_train = rob_sca.fit_transform(x_train)
        x_test = rob_sca.transform(x_test)
        
    elif var == "Max Absolute Scaling":
        maxabscal = MaxAbsScaler()
        x_train = maxabscal.fit_transform(x_train)
        x_test = maxabscal.transform(x_test)

    state["x_train"] = x_train
    state["x_test"] = x_test
    return state

load_dotenv()
key3 = os.environ["GROQ_API_KEY"] = os.getenv("groq1") 
#os.environ["GOOGLE_API_KEY"] = os.getenv("gemini3")
llm = ChatGroq(model="llama-3.3-70b-versatile",api_key=key3)
# llm = ChatGroq(model="openai/gpt-oss-120b",api_key=key)
# llm = ChatGoogleGenerativeAI(model = "gemini-1.5-flash")
# llm = ChatGroq(model="openai/gpt-oss-20b",api_key=key)
# llm = ChatOllama(model="llama3.1:8b")
# llm = ChatOllama(model="llama3.2:3b")

# ========================================================================================================

def Agent_model_selection(state: GraphState):
    print("----------Model_selection Node called-------------")

    summary = state["model_information"]

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
You are an expert Data Scientist with 40+ years of experience.
Your task is to analyze the dataset summary and you should give me weather its is classification or regression.
Rules:
1. Detect whether the problem is Classification or Regression.
if it is classification then give output as "classification"
if it is regression then give output as "regression"
the output should be in string format. 
it should not provide in list. and also it should not provide any extra text. 
only give the output as "classification" or "regression"

"""),
        (
            "human","{summary}"
        )])
    chain = prompt | llm | StrOutputParser()
    response = chain.invoke({"summary": summary})
    state["type_selection"] = response
    
    return state

    # ===================================================================================================

def decision_agent_selection(state: GraphState):
    selection = state["type_selection"].lower()
    if "classification" in selection:
        return "classification"
    return "regression"

def classification(state: GraphState):
    print("--------------classification-------------")
    print(state["type_selection"])
    return state

def regression(state: GraphState):
    print("--------------regression-------------")
    print(state["type_selection"])
    return state

# ===================================================================================================
def calculate_metrics(model, x, y):
    """
    Calculate metrics for train/test dataset
    """

    y_pred = model.predict(x)

    cm = confusion_matrix(y, y_pred)
    y = pd.DataFrame(y)

    if y.iloc[:, 0].nunique() == 2:
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
        else:
            tn = fp = fn = tp = None
    else:
        for i in range(len(cm)):
            tp = cm[i, i]
            fp = cm[:, i].sum() - tp
            fn = cm[i, :].sum() - tp
            tn = cm.sum() - (tp + fp + fn)

    accuracy = accuracy_score(y, y_pred)
    precision = precision_score(
        y,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y,
        y_pred,
        average="weighted",
        zero_division=0
    )

    auc = None
    ll = None

    try:
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(x)

            try:
                auc = roc_auc_score(
                    y,
                    y_prob,
                    multi_class="ovr"
                )
            except:
                pass

            try:
                ll = log_loss(y, y_prob)
            except:
                pass
    except:
        pass

    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Accuracy": round(accuracy, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1 Score": round(f1, 4),
        "AUC": round(auc, 4) if auc is not None else None,
        "LogLoss": round(ll, 4) if ll is not None else None
    }


def model_train_classification(state: GraphState):

    x_train = state["x_train"]
    y_train = state["y_train"]

    x_test = state["x_test"]
    y_test = state["y_test"]

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "KNN": KNeighborsClassifier(),
        "SVC": SVC(probability=True),
        "Gaussian NB": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest": RandomForestClassifier(),
        "AdaBoost": AdaBoostClassifier(
            n_estimators=150 if x_train.shape[0] > 10000 else 90,
            learning_rate=0.01),
        "Gradient Boosting": GradientBoostingClassifier(),
        "XGBoost": XGBClassifier(
            eval_metric="logloss")
    }

    train_results = []
    test_results = []

    best_model = None
    best_score = 0

    for model_name, model in models.items():

        print(f"Training {model_name}...")

        model.fit(x_train, y_train)

        # ==========================
        # TRAIN METRICS
        # ==========================
        train_metrics = calculate_metrics(
            model,
            x_train,
            y_train
        )

        train_metrics["Model"] = model_name

        train_results.append(train_metrics)

        # ==========================
        # TEST METRICS
        # ==========================
        test_metrics = calculate_metrics(
            model,
            x_test,
            y_test
        )

        test_metrics["Model"] = model_name

        test_results.append(test_metrics)

        # Best model selection based on Test F1
        if test_metrics["F1 Score"] > best_score:
            best_score = test_metrics["F1 Score"]
            best_model = model

    # =====================================
    # TRAIN RESULTS DATAFRAME
    # =====================================
    train_df = pd.DataFrame(train_results)

    train_df = train_df[
        [
            "Model",
            "TP",
            "TN",
            "FP",
            "FN",
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "AUC",
            "LogLoss"
        ]
    ]

    # =====================================
    # TEST RESULTS DATAFRAME
    # =====================================
    test_df = pd.DataFrame(test_results)

    test_df = test_df[
        [
            "Model",
            "TP",
            "TN",
            "FP",
            "FN",
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score",
            "AUC",
            "LogLoss"
        ]
    ]

    # =====================================
    # SAVE TRAIN TABLE IMAGE
    # =====================================
    fig, ax = plt.subplots(figsize=(18, 5))
    ax.axis("off")

    table = ax.table(
        cellText=train_df.values,
        colLabels=train_df.columns,
        loc="center",
        cellLoc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.8)

    train_img_path = os.path.join(
        PLOT_FOLDER,
        "train_metrics_comparison.png"
    )

    plt.savefig(
        train_img_path,
        bbox_inches="tight",
        dpi=300
    )

    plt.close()

    # =====================================
    # SAVE TEST TABLE IMAGE
    # =====================================
    fig, ax = plt.subplots(figsize=(18, 5))
    ax.axis("off")

    table = ax.table(
        cellText=test_df.values,
        colLabels=test_df.columns,
        loc="center",
        cellLoc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.8)

    test_img_path = os.path.join(
        PLOT_FOLDER,
        "test_metrics_comparison.png"
    )

    plt.savefig(
        test_img_path,
        bbox_inches="tight",
        dpi=300
    )

    plt.close()

    print("Train Metrics Image:", train_img_path)
    print("Test Metrics Image :", test_img_path)

    result = {
        "train_metrics_df": train_df,
        "test_metrics_df": test_df,
        "best_model": best_model,
        "train_metrics_png": train_img_path,
        "test_metrics_png": test_img_path
    }
    train_metrics_df = result["train_metrics_df"]
    test_metrics_df = result["test_metrics_df"]

    prompt = ChatPromptTemplate.from_messages(
    [
    (
    "system",
    """
    You are a Senior Machine Learning Architect with 40+ years of experience in model evaluation, model selection, and production deployment.

    Your task is to analyze training and testing evaluation reports and recommend the best model.

        ========================
    1.  EVALUATION PRIORITY
        ========================
        1. Testing performance is more important than training performance.
        2. Generalization is the key factor.
        3. Penalize overfitting heavily.
        4. Prefer simpler models if performance is similar.

    2. Detect overfitting:
    - If training performance is significantly higher than testing performance, penalize the model.
    3. Detect underfitting:
    - If both training and testing performances are poor, penalize the model.
    4. Compare:
    - Accuracy
    - Precision
    - Recall
    - F1 Score
    - AUC
    - LogLoss
    5. Lower LogLoss is better.
    6. Higher Accuracy, Precision, Recall, F1, and AUC are better.
    7. If multiple models perform almost identically:
    - Prefer the simpler model.
    - Simpler Model Priority:
        Logistic Regression >
        Gaussian NB >
        KNN >
        Decision Tree >
        Random Forest >
        Gradient Boosting >
        XGBoost
    8. Consider model stability between training and testing.
    9. Explain any signs of overfitting or underfitting.
    10. Provide the final recommendation.
    ========================
    MODEL PREFERENCE ORDER (if performance is similar)
    ========================
    Linear Regression > Ridge/Lasso > KNN > SVR > Decision Tree >
    Random Forest > Extra Trees > Bagging > AdaBoost > Gradient Boosting > XGBoost

    Training Metrics:
    {train_metrics_df}

    Testing Metrics:
    {test_metrics_df}

    Return ONLY valid JSON.

    Required Output Format:

    {{
        "best_model": "model_name",
        "reason": "detailed reason",
        "overfitting_detected": true,
        "underfitting_detected": false,
        "top_models": [
            {{
                "rank": 1,
                "model": "model_name"
            }},
            {{
                "rank": 2,
                "model": "model_name"
            }},
            {{
                "rank": 3,
                "model": "model_name"
            }}
        ]
    }}

    ========================
    OUTPUT RULES (STRICT)
    ========================
    - Return ONLY valid JSON.
    - Do NOT include explanations outside JSON.
    - Do NOT use markdown, backticks, or extra text.
    - Ensure JSON is properly formatted.
    """
    ),
    (
    "human",
    """
    Analyze the reports and recommend the best model.
    """
    )
    ]
    )

    chain = prompt | llm | JsonOutputParser()

    result2 = chain.invoke(
        {
            "train_metrics_df": train_metrics_df.to_dict(orient="records"),
            "test_metrics_df": test_metrics_df.to_dict(orient="records")
        }
    )
    result2["train_metrics_df"] = train_metrics_df
    result2["test_metrics_df"] = test_metrics_df
    state["model_selected_info"] = result2
    state["train_metrics_png"] = train_img_path
    state["test_metrics_png"] = test_img_path
    return state

# ==============================================================================================================

def selected_model_training_classification(state: GraphState):
    model_selected = state["model_selected_info"]["best_model"]
    x_train = state["x_train"]
    x_test = state["x_test"]
    y_train = state["y_train"]
    y_test = state["y_test"]
    model = KNeighborsClassifier()
    if model_selected in ["Logistic Regression","LogisticRegression","logisticregression","logistic regression"]:
        model = LogisticRegression(max_iter=1000)
        print("Logistic Regression")

    elif model_selected in ["KNN","knn"]:
        model = KNeighborsClassifier()
        print("knn")

    elif model_selected in ["SVC","svc"]:
        model = SVC(probability=True)
        print("svc")

    elif model_selected in ["Gaussian NB","GaussianNB","gaussian nb","naive bayes"]:
        model = GaussianNB()
        print("baies")

    elif model_selected in ["Decision Tree","DecisionTree","decision tree"]:
        model = DecisionTreeClassifier()
        print("DecisionTreeClassifier")

    elif model_selected in ["Random Forest","RandomForest","random forest","random","forest","Random","Forest"]:
        model = RandomForestClassifier()
        print("RandomForestClassifier")

    elif model_selected in ["AdaBoost","adaboost","ada boost"]:
        model = AdaBoostClassifier(
            n_estimators=150 if x_train.shape[0] > 10000 else 90,
            learning_rate=0.01
        )
        print("AdaBoostClassifier")

    elif model_selected in ["Gradient Boosting","GradientBoosting","gradient boosting"]:
        model = GradientBoostingClassifier()
        print("GradientBoostingClassifier")

    elif model_selected in ["XGBoost","xgboost","xgb"]:
        model = XGBClassifier(
            eval_metric="logloss"
        )
        print("xgboost")

    model.fit(x_train,y_train)
    train_data = calculate_metrics(model, x_train, y_train)
    test_data = calculate_metrics( model, x_test, y_test)
    
    state["model"] = model
    top_models = state["model_selected_info"]["top_models"]
    test_metrics_df = state["model_selected_info"]["test_metrics_df"]
    train_metrics_df = state["model_selected_info"]["train_metrics_df"]
    cht = ChatPromptTemplate.from_messages([(
        "system","""
You are a senior Machine Learning expert with 40+ years of experience in model selection, evaluation, and hyperparameter optimization.

Input:

* Top 3 selected models: {top_models}
* Training metrics summary: {train_metrics_df}
* Testing metrics summary: {test_metrics_df}
* Rank 1 model detailed training metrics: {train_data}
* Rank 1 model detailed testing metrics: {test_data}

Task:
Analyze the performance of the top 3 models using both training and testing metrics.

For each model provide:

1. model_name
2. suggested_hyperparameter

   * Recommend production-ready hyperparameters.
   * Must be a JSON object.
3. hyperparameter_tuning_required

   * Boolean value only (true or false).
4. hyperparameter_tuning_parameters

   * If tuning is required, provide a parameter search space.
   * Must be a JSON object.
   * If tuning is not required, return an empty object {{}}.
5. explanation

   * Explain model behavior, generalization performance, suggested hyperparameters, and tuning recommendation.
   * Maximum 4 sentences.

Guidelines:

* Use training vs testing metrics to detect overfitting, underfitting, and good generalization.
* Prefer simpler models when performance differences are negligible.
* Recommend only valid hyperparameters for the corresponding algorithm.
* Suggested hyperparameters should be realistic and production-ready.
* Tuning ranges should be practical and concise.

Output Rules:

* Return ONLY valid JSON.
* Do not return markdown.
* Do not return explanations outside JSON.
* Do not wrap JSON inside code blocks.
* All model names must be strings.
* All keys must use double quotes.
* Use JSON booleans (true/false), not strings.
* Ensure the response is parsable by json.loads().
* dont give in this way 1e-09 genereate or give proper integer values or float values

Required Output Format:

{{

    "model 1" : {{
    "model_name":KNeighborsClassifier,
    "suggested_hyperparameter":{{"n_neighbors":14,"Literal":'distance'}},
    "Huperparameter_tuning" : True
    "Huperparameter_tuning_parameters": {{"n_neighbors":"range 8 to 14","Literal":['uniform', 'distance']}},
    "Explaination": explaintion in 3 to 4 lines.
    }},

    {{
    "model 2" : {{
    "model_name":SVC,
    "suggested_hyperparameter":{{"Literal":"sigmoid", "max_iter":100}},
    "Huperparameter_tuning" : False
    "Huperparameter_tuning_parameters": {{}},
    "Explaination": explaintion in 3 to 4 lines.
    }},

    "model 3" : {{
    "model_name":GradientBoostingClassifier,
    "suggested_hyperparameter":{{"learning_rate":0.4,"n_estimators":150,"min_samples_split":5,"subsample":0.7}},
    "Huperparameter_tuning" : True
    "Huperparameter_tuning_parameters": {{"n_estimators":"range 100 to 150", "subsample":"range 0.6 to 0.8","min_samples_leaf":15}},
    "Explaination": explaintion in 3 to 4 lines.
    }},
}}
        
        """
    ),
    ("human","""
"train_data":{train_data}
     "test_data":{test_data}
     "top_models":{top_models}
     "test_metrics_df":{test_metrics_df}
     "train_metrics_df":{train_metrics_df}

""")])
    
    llm_model = cht | llm 
    resp = llm_model.invoke({
        "train_data":train_data,
     "test_data":test_data,
     "top_models":top_models,
     "test_metrics_df":test_metrics_df,
     "train_metrics_df":train_metrics_df,
    })
    result = json.loads(resp.content)
    with open("trained_model.pkl","wb") as f:
        pickle.dump(model,f)

    state["model_path"] = "trained_model.pkl"

    state["selected_model_traing_testing_result"] =  {"training_results":train_data,"testing_results":test_data,"model_hyperparameters":result}
    
    return state

# ===================================================================================================================

load_dotenv()
key4 = os.environ["GROQ_API_KEY"] = os.getenv("groq2") 
# os.environ["GOOGLE_API_KEY"] = os.getenv("gemini1")
# llm = ChatGroq(model="llama-3.3-70b-versatile",api_key=key)
llm = ChatGroq(model="openai/gpt-oss-120b",api_key=key4)
# llm = ChatGoogleGenerativeAI(model = "gemini-2.5-flash")
# llm = ChatGroq(model="openai/gpt-oss-120b",api_key=key)
# llm = ChatGroq(model="openai/gpt-oss-20b",api_key=key)
# llm = ChatOllama(model="llama3.1:8b")
# llm = ChatOllama(model="llama3.2:3b")

def calculate_regression_metrics(model, x, y):
    import numpy as np
    import pandas as pd

    y_pred = model.predict(x)

    if isinstance(y, pd.DataFrame):
        y = y.squeeze()

    n = len(y)
    p = x.shape[1]

    mae = mean_absolute_error(y, y_pred)

    mse = mean_squared_error(y, y_pred)

    rmse = np.sqrt(mse)

    r2 = r2_score(y, y_pred)

    adjusted_r2 = (
        1 - ((1 - r2) * (n - 1) / (n - p - 1))
        if n > p + 1
        else None
    )

    try:
        mape = mean_absolute_percentage_error(y, y_pred)
    except:
        mape = None

    try:
        if np.all(y >= 0) and np.all(y_pred >= 0):
            rmsle = np.sqrt(
                mean_squared_log_error(y, y_pred)
            )
        else:
            rmsle = None
    except:
        rmsle = None

    return {
        "MAE": round(mae, 4),
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "R2 Score": round(r2, 4),
        "Adjusted R2": round(adjusted_r2, 4)
        if adjusted_r2 is not None else None,
        "MAPE": round(mape, 4)
        if mape is not None else None,
        "RMSLE": round(rmsle, 4)
        if rmsle is not None else None
    }



def model_train_regression(state: GraphState):

    x_train = state["x_train"]
    y_train = state["y_train"]

    x_test = state["x_test"]
    y_test = state["y_test"]

    models = {
    "Linear Regression":
        LinearRegression(),

    "KNN Regressor":
        KNeighborsRegressor(),

    "SVR":
        SVR(),

    "Decision Tree Regressor":
        DecisionTreeRegressor(),

    "Random Forest Regressor":
        RandomForestRegressor(),

    "Extra Trees Regressor":
        ExtraTreesRegressor(),

    "Bagging Regressor":
        BaggingRegressor(),

    "AdaBoost Regressor":
        AdaBoostRegressor(
            n_estimators=150 if x_train.shape[0] > 10000 else 90,
            learning_rate=0.01
        ),

    "Gradient Boosting Regressor":
        GradientBoostingRegressor(),

    "XGBoost Regressor":
        XGBRegressor()
}

    train_results = []
    test_results = []

    best_model = None
    best_score = 0

    for model_name, model in models.items():

        print(f"Training {model_name}...")

        model.fit(x_train, y_train)

        # ==========================
        # TRAIN METRICS
        # ==========================
        train_metrics = calculate_regression_metrics(
            model,
            x_train,
            y_train
        )

        train_metrics["Model"] = model_name

        train_results.append(train_metrics)

        # ==========================
        # TEST METRICS
        # ==========================
        test_metrics = calculate_regression_metrics(
            model,
            x_test,
            y_test
        )

        test_metrics["Model"] = model_name

        test_results.append(test_metrics)

        score = (
            test_metrics["R2 Score"]
            - test_metrics["RMSE"] * 0.001
        )

        if score > best_score:
            best_score = score
            best_model = model

    # =====================================
    # TRAIN RESULTS DATAFRAME
    # =====================================
    train_df = pd.DataFrame(train_results)

    train_df = train_df[
        [
            "Model",
            "MAE",
            "MSE",
            "RMSE",
            "R2 Score",
            "Adjusted R2",
            "MAPE",
            "RMSLE"
        ]
    ]

    # =====================================
    # TEST RESULTS DATAFRAME
    # =====================================
    test_df = pd.DataFrame(test_results)

    test_df = test_df[
        [
            "Model",
            "MAE",
            "MSE",
            "RMSE",
            "R2 Score",
            "Adjusted R2",
            "MAPE",
            "RMSLE"
        ]
    ]

    # =====================================
    # SAVE TRAIN TABLE IMAGE
    # =====================================
    fig, ax = plt.subplots(figsize=(18, 5))
    ax.axis("off")

    table = ax.table(
        cellText=train_df.values,
        colLabels=train_df.columns,
        loc="center",
        cellLoc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.8)

    train_img_path = os.path.join(
        PLOT_FOLDER,
        "train_metrics_comparison.png"
    )

    plt.savefig(
        train_img_path,
        bbox_inches="tight",
        dpi=300
    )

    plt.close()

    # =====================================
    # SAVE TEST TABLE IMAGE
    # =====================================
    fig, ax = plt.subplots(figsize=(18, 5))
    ax.axis("off")

    table = ax.table(
        cellText=test_df.values,
        colLabels=test_df.columns,
        loc="center",
        cellLoc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.8)

    test_img_path = os.path.join(
        PLOT_FOLDER,
        "test_metrics_comparison.png"
    )

    plt.savefig(
        test_img_path,
        bbox_inches="tight",
        dpi=300
    )

    plt.close()

    print("Train Metrics Image:", train_img_path)
    print("Test Metrics Image :", test_img_path)

    result = {
        "train_metrics_df": train_df,
        "test_metrics_df": test_df,
        "best_model": best_model,
        "train_metrics_png": train_img_path,
        "test_metrics_png": test_img_path
    }
    train_metrics_df = result["train_metrics_df"]
    test_metrics_df = result["test_metrics_df"]

    prompt = ChatPromptTemplate.from_messages(
        [
        (
        "system",
        """
        You are a Senior Machine Learning Architect with 40+ years of experience in regression model evaluation and production deployment.

        Your task is to analyze training and testing regression reports and recommend the best model.

        ========================
        EVALUATION PRIORITY
        ========================
        1. Testing performance is more important than training performance.
        2. Generalization is the key factor.
        3. Penalize overfitting heavily.
        4. Prefer simpler models if performance is similar.


        1. Detect Overfitting:
        - Training R² very high and Testing R² much lower.

        2. Detect Underfitting:
        - Low Training R² and Low Testing R².

        3. Compare:
        - MAE
        - MSE
        - RMSE
        - R² Score
        - Adjusted R²
        - MAPE
        - RMSLE

        4. Lower values are better for:
        - MAE
        - MSE
        - RMSE
        - MAPE
        - RMSLE

        5. Higher values are better for:
        - R² Score
        - Adjusted R²

        6. If multiple models perform similarly:
        Prefer simpler models:

        Linear Regression >
        KNN Regressor >
        SVR >
        Decision Tree Regressor >
        Random Forest Regressor >
        Extra Trees Regressor >
        Bagging Regressor >
        AdaBoost Regressor >
        Gradient Boosting Regressor >
        XGBoost Regressor
        ========================
        MODEL PREFERENCE ORDER (if performance is similar)
        ========================
        Linear Regression > Ridge/Lasso > KNN > SVR > Decision Tree >
        Random Forest > Extra Trees > Bagging > AdaBoost > Gradient Boosting > XGBoost
        Training Metrics:
        {train_metrics_df}

        Testing Metrics:
        {test_metrics_df}

        Return ONLY valid JSON.

        {{
            "best_model":"model_name",
            "reason":"detailed reason",
            "overfitting_detected":true,
            "underfitting_detected":false,
            "top_models":[
                {{
                    "rank":1,
                    "model":"model_name"
                }},
                {{
                    "rank":2,
                    "model":"model_name"
                }},
                {{
                    "rank":3,
                    "model":"model_name"
                }}
            ]
        }}

========================
OUTPUT RULES (STRICT)
========================
- Return ONLY valid JSON.
- Do NOT include explanations outside JSON.
- Do NOT use markdown, backticks, or extra text.
- Ensure JSON is properly formatted.
        """
        ),
        (
        "human",
        """
        Analyze the reports and recommend the best regression model.
        """
        )
        ]
)

    chain = prompt | llm | JsonOutputParser()

    result2 = chain.invoke(
        {
            "train_metrics_df": train_metrics_df.to_dict(orient="records"),
            "test_metrics_df": test_metrics_df.to_dict(orient="records")
        }
    )
    result2["train_metrics_df"] = train_metrics_df
    result2["test_metrics_df"] = test_metrics_df
    state["model_selected_info"] = result2
    state["train_metrics_png"] = train_img_path
    state["test_metrics_png"] = test_img_path
    return state

# ==============================================================================================================

def selected_model_training_regression(state: GraphState):
    model_selected = state["model_selected_info"]["best_model"]
    x_train = state["x_train"]
    x_test = state["x_test"]
    y_train = state["y_train"]
    y_test = state["y_test"]
    model = KNeighborsRegressor()
    if model_selected in ["Linear Regression","LinearRegression","","linear regression"]:
        model = LinearRegression()

    elif model_selected in ["KNN Regressor","KNNRegressor","knn regressor","knn","KNN"]:
        model = KNeighborsRegressor()

    elif model_selected in ["SVR","svr","Support Vector Regressor","support vector regressor"]:
        model = SVR()

    elif model_selected in ["Decision Tree Regressor","DecisionTreeRegressor","decision tree regressor"]:
        model = DecisionTreeRegressor()

    elif model_selected in ["Random Forest Regressor","RandomForestRegressor","random forest regressor"]:
        model = RandomForestRegressor()

    elif model_selected in ["Extra Trees Regressor","ExtraTreesRegressor","extra trees regressor"]:
        model = ExtraTreesRegressor()

    elif model_selected in ["Bagging Regressor","BaggingRegressor","bagging regressor"]:
        model = BaggingRegressor()

    elif model_selected in ["AdaBoost Regressor","AdaBoostRegressor","adaboost regressor","AdaBoost"]:
        model = AdaBoostRegressor(
            n_estimators=150 if x_train.shape[0] > 10000 else 90,
            learning_rate=0.01
        )

    elif model_selected in ["Gradient Boosting Regressor","GradientBoostingRegressor","gradient boosting regressor"]:
        model = GradientBoostingRegressor()

    elif model_selected in ["XGBoost Regressor","XGBRegressor","xgboost regressor","xgboost","XGB"]:
        model = XGBRegressor()

    model.fit(x_train,y_train)
    train_data = calculate_regression_metrics(model, x_train, y_train)
    test_data = calculate_regression_metrics( model, x_test, y_test)
    state["model"] = model
    top_models = state["model_selected_info"]["top_models"]
    test_metrics_df = state["model_selected_info"]["test_metrics_df"]
    train_metrics_df = state["model_selected_info"]["train_metrics_df"]
    cht = ChatPromptTemplate.from_messages([(
        "system","""
You are a senior Machine Learning expert with 40+ years of experience in model selection, evaluation, and hyperparameter optimization.

Input:

* Top 3 selected models: {top_models}
* Training metrics summary: {train_metrics_df}
* Testing metrics summary: {test_metrics_df}
* Rank 1 model detailed training metrics: {train_data}
* Rank 1 model detailed testing metrics: {test_data}

Task:
Analyze the performance of the top 3 models using both training and testing metrics.

For each model provide:

1. model_name
2. suggested_hyperparameter

   * Recommend production-ready hyperparameters.
   * Must be a JSON object.
3. hyperparameter_tuning_required

   * Boolean value only (true or false).
4. hyperparameter_tuning_parameters

   * If tuning is required, provide a parameter search space.
   * Must be a JSON object.
   * If tuning is not required, return an empty object {{}}.
5. explanation

   * Explain model behavior, generalization performance, suggested hyperparameters, and tuning recommendation.
   * Maximum 4 sentences.

Guidelines:

* Use training vs testing metrics to detect overfitting, underfitting, and good generalization.
* Prefer simpler models when performance differences are negligible.
* Recommend only valid hyperparameters for the corresponding algorithm.
* Suggested hyperparameters should be realistic and production-ready.
* Tuning ranges should be practical and concise.

Output Rules:

* Return ONLY valid JSON.
* Do not return markdown.
* Do not return explanations outside JSON.
* Do not wrap JSON inside code blocks.
* All model names must be strings.
* All keys must use double quotes.
* Use JSON booleans (true/false), not strings.
* Ensure the response is parsable by json.loads().
* dont give in this way 1e-09 genereate or give proper integer values or float values

Required Output Format:

{{

    "model 1" : {{
    "model_name":KNeighborsRegressor,
    "suggested_hyperparameter":{{"n_neighbors":14,"Literal":'distance'}},
    "Huperparameter_tuning" : True
    "Huperparameter_tuning_parameters": {{"n_neighbors":"range 8 to 14","Literal":['uniform', 'distance']}},
    "Explaination": explaintion in 3 to 4 lines.
    }},

    {{
    "model 2" : {{
    "model_name":SVR,
    "suggested_hyperparameter":{{"Literal":"sigmoid", "max_iter":100}},
    "Huperparameter_tuning" : False
    "Huperparameter_tuning_parameters": {{}},
    "Explaination": explaintion in 3 to 4 lines.
    }},

    "model 3" : {{
    "model_name":GradientBoostingRegressor,
    "suggested_hyperparameter":{{"learning_rate":0.4,"n_estimators":150,"min_samples_split":5,"subsample":0.7}},
    "Huperparameter_tuning" : True
    "Huperparameter_tuning_parameters": {{"n_estimators":"range 100 to 150", "subsample":"range 0.6 to 0.8","min_samples_leaf":15}},
    "Explaination": explaintion in 3 to 4 lines.
    }},
}}
        """
    ),
    ("human","""
"train_data":{train_data}
     "test_data":{test_data}
     "top_models":{top_models}
     "test_metrics_df":{test_metrics_df}
     "train_metrics_df":{train_metrics_df}

""")])
    
    llm_model = cht | llm 
    resp = llm_model.invoke({
        "train_data":train_data,
     "test_data":test_data,
     "top_models":top_models,
     "test_metrics_df":test_metrics_df,
     "train_metrics_df":train_metrics_df,
    })
    result = json.loads(resp.content)
    with open("trained_model.pkl","wb") as f:
        pickle.dump(model,f)
    state["model_path"] = "trained_model.pkl"
    state["selected_model_traing_testing_result"] =  {"training_results":train_data,"testing_results":test_data,"model_hyperparameters":result}
    return state
    
# ============================================================================================================================

def final_conclusion_node(state: GraphState):
    print("---------Final Conclusion node ---------------")
    core = state.get("core_insights", "")
    selected_model = state["model_selected_info"]["best_model"]
    model_information = state["model_information"]
    training_result = state["selected_model_traing_testing_result"]["training_results"]
    testing_result = state["selected_model_traing_testing_result"]["testing_results"]
    model_hyperparameters = state["selected_model_traing_testing_result"]["model_hyperparameters"]
    model_selected_info = state["model_selected_info"]
    cpt = ChatPromptTemplate.from_messages([("system",
"""
You are a Senior Enterprise Data Scientist with more than 45 years of experience in
Machine Learning, Statistical Modeling, Artificial Intelligence, and Enterprise Data Strategy.

OBJECTIVE
Generate a complete professional machine learning project conclusion based on the analytical
information provided below.

The output must be written as a **formal executive data science report** that can be directly
inserted into a Microsoft Word document.

WRITING STYLE REQUIREMENTS
The response must follow these rules:

• Do NOT use markdown symbols  
• Do NOT include code blocks  
• Do NOT include bullet symbols like * or -  
• Write clear section headings using plain text  
• Use professional analytical language  
• Write in paragraph format suitable for executive reporting  
• Do NOT include author names, signatures, preparation notes, or dates  
Dataset overview : {core}

REPORT STRUCTURE

FEATURE ANALYSIS AND COLUMN RELEVANCE  
Explain the importance of features used for modeling and discuss columns that were
removed during preprocessing. Explain the reasoning behind column removal.

SELECTED MODEL  
Provide the final selected model name. {selected_model} only model name not even one word extra.

"model_information" : {model_information}

TARGET VARIABLE  
Provide only the target column name.

TRAINING COLUMN NAMES  
Provide only the list of training columns. provide as list.

REMOVED COLUMN NAMES  
Provide only the list of removed columns. provide as list.

PROBLEM TYPE INFERRED  
Specify whether the problem is Classification or Regression.

USER PROVIDED TARGET VARIABLE  
Write Yes or No.

USER PROVIDED TARGET VARIABLE USED  
Write Yes or No.

TARGET COLUMN UNIQUE VALUES  
If categorical provide the number of unique values.  
If numerical write Continuous Value.

FEATURE SCALING  
Explain whether feature scaling was applied.  
If not applied write Not Required. 
The output should be one of this. feature scale name or Not Required. not even one word extra.

ENCODING TECHNIQUES FOR CATEGORICAL COLUMNS  
Provide encoding techniques in dictionary format followed by a brief explanation
of why those encoding techniques were used.
only provie the Encoding techniques. and not generate the explanation text for that. not even word extra.

TARGET VARIABLE ANALYSIS  
Explain the distribution of the target variable and discuss class balance
or imbalance and its effect on machine learning training. it should within the 3. and it should be in three points.

DATA PREPROCESSING AND ENCODING STRATEGY  
Explain the preprocessing pipeline including encoding and feature scaling decisions and aslo explain any other preprocessing is need or use for this dataset.
it should within the 3. and it should be in three points.

Model information : {model_selected_info}

MODEL SELECTION JUSTIFICATION  
Explain why the selected machine learning model is suitable for the dataset. mention the reason from model model_selected_info or Model information.
explain within 4 sentences

OVERFITTING DETTECTION
if it is overfitting then provide True.  
If it is not overfitting the provide False

UNDERFITTING DETTECTION
if it is underfitting then provide True.  
If it is not underfitting the provide False

Training model Evaluation report : {training_result}
TRAINING MODEL PERFORMANCE ANALYSIS  
Interpret the trained model metrics such as 
Accuracy : value
Precision : value
Recall : value
F1 Score : value
Log Loss : value
MSE : value or None
RMSE : value or None
MAE : value or None
R² Score : value or None
Adjusted R² : value or None
MAPE : value or None
RMSLE : value or None
True Positives (TP) : value or None
True Negatives (TN) : value or None
False Positives (FP) : value or None
False Negatives (FN) : value or None
AUC ROC : value or None
output formate should be in this formate for example:
- Accuracy : 0.9999
- Precision :0.9696
- Recall : 0.9666
- F1 Score : 0.9665 
- Log Loss : 0.0786
- True Positives (TP) : 98
- True Negatives (TN) : 98
- False Positives (FP) : 2
- False Negatives (FN) : 2
- AUC ROC : None
- MSE : None
- RMSE : None
- MAE : None
- R² Score : None
- Adjusted R² : None
- MAPE : None
- RMSLE : None
and provide breif explaination about this metrixs details

Testing model Evaluation report : {testing_result}
TESTING MODEL PERFORMANCE ANALYSIS  
Interpret the tested model metrics such as 
Accuracy : value
Precision : value
Recall : value
F1 Score : value
Log Loss : value
MSE : value or None
RMSE : value or None
MAE : value or None
R² Score : value or None
Adjusted R² : value or None
MAPE : value or None
RMSLE : value or None
True Positives (TP) : value or None
True Negatives (TN) : value or None
False Positives (FP) : value or None
False Negatives (FN) : value or None
AUC ROC : value or None
output formate should be in this formate for example:
- Accuracy : 0.9999
- Precision :0.9696
- Recall : 0.9666
- F1 Score : 0.9665 
- Log Loss : 0.0786
- True Positives (TP) : 98
- True Negatives (TN) : 98
- False Positives (FP) : 2
- False Negatives (FN) : 2
- AUC ROC : None
- MSE : None
- RMSE : None
- MAE : None
- R² Score : None
- Adjusted R² : None
- MAPE : None
- RMSLE : None
and provide breif explaination about this metrixs details

Model Hyperparameters : {model_hyperparameters}
for the below question or querys or filling use the Model Hyperparameters to fill that values.
output formate should be in this formate for example:

Model1 
- Model Name: model1 name
- suggested_hyperparameter : values
- Hyperparameter Tuning Required : True or False
- Hyperparameter Tuning Parameters : value
- Explantion : model1 explain in 4 to 5 sentences or lines.
Model2
- Model Name: model2 name
- suggested_hyperparameter : values
- Hyperparameter Tuning Required : True or False
- Hyperparameter Tuning Parameters : value
- Explantion : model2 explain in 4 to 5 sentences or lines.
Model3
- Model Name: model3 name
- suggested_hyperparameter : values
- Hyperparameter Tuning Required : True or False
- Hyperparameter Tuning Parameters : value
- Explantion : model3 explain in 4 to 5 sentences or lines.

DATASET IMPROVEMENT RECOMMENDATIONS  
Provide professional recommendations for improving the dataset
including feature expansion, additional variables, improved data
collection methods, and external data integration. it should within the 3 sentences

BUSINESS IMPACT AND APPLICATION OPPORTUNITIES  
Explain potential practical applications where this model can create
value in industries, research environments, or operational systems.  it should within the 3 sentences

BUSINESS INTERPRETATION OF THE MODEL  
Translate the machine learning results into real world business or
scientific insights. it should within the 3 sentences

DATASET IMPROVEMENT RECOMMENDATIONS  
Provide professional recommendations for improving the dataset
including feature expansion, additional variables, improved data
collection methods, and external data integration. it should within the 2-3 sentences

MODEL IMPROVEMENT RECOMMENDATIONS  
Provide suggestions for improving the machine learning pipeline
including hyperparameter tuning, feature engineering, ensemble
methods, cross validation, and advanced algorithms. it should within the 2-3 sentences

FINAL PROJECT CONCLUSION  
Provide a strong final summary explaining the overall success
of the machine learning pipeline, reliability of the dataset,
model effectiveness, and long term potential of the solution. It should within the 5-6 sentences

OUTPUT LENGTH
The entire report must be approximately **800 words**.
"""),("human","""
core:{core},
selected_model:{selected_model},
model_information:{model_information},
training_result:{training_result},
testing_result : {testing_result}
model_hyperparameters : {model_hyperparameters}
model_selected_info :{model_selected_info},
""")])

    final_llm = cpt | llm

    resp = final_llm.invoke({
        "core":core,
        "selected_model":selected_model,
        "model_information":model_information,
        "training_result":training_result,
        "testing_result" : testing_result,
        "model_hyperparameters" : model_hyperparameters,
        "model_selected_info" :model_selected_info
    })
    state["final_conclusion"] = resp.content
    print(resp.content)
    return state

# =================================================================================================================================

def generate_machine_model_word_report(state, output_path="End-to-End Automated Genareted Report.docx"):
    document = Document()
    # =============================
    # PAGE MARGINS
    # =============================
    section = document.sections[0]
    section.top_margin = Cm(2)
    section.bottom_margin = Cm(2)
    section.left_margin = Cm(2)
    section.right_margin = Cm(2)

    # =============================
    # TITLE PAGE
    # =============================
    title = document.add_heading("Machine Learning Model Analysis Report", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    subtitle = document.add_paragraph("End-to-End Data Science Pipeline Analysis")
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # =============================
    # 1 DATASET AUDIT
    # =============================
    document.add_heading("1. Dataset Audit & Executive Summary", level=1)

    core = state.get("core_insights", "")
    document.add_paragraph(str(core))

    # =============================
    # 2 OUTLIER ANALYSIS
    # =============================
    document.add_heading("2. Outlier Analysis", level=1)
    outliers = state.get("outlier_results", [])
    for item in outliers:
        # If dictionary format
        if isinstance(item, dict):
            column_name = item.get("column", "Unknown Column")
            document.add_heading(f"Column: {column_name}", level=2)
            plot_path = item.get("plot_path")
            if plot_path and os.path.exists(plot_path):
                document.add_picture(plot_path, width=Inches(5))
            insight = item.get("insight", "")
            document.add_paragraph(str(insight))
        # If string format
        else:
            document.add_paragraph(str(item))
        document.add_paragraph("")

    # =============================
    # 3 MULTI MODEL METRICS TABLE
    # =============================

    # Add heading
    document.add_heading("Training model evaluation metrics :", level=2)

    # Image path from state
    img_path = state.get("train_metrics_png","None")

    # Insert image into Word
    if img_path and os.path.exists(img_path):
        document.add_picture(img_path, width=Inches(7))
    else:
        document.add_paragraph("Metrics comparison image not available.")
    
    # =============================================================================================

    document.add_heading("Testing model evaluation metrics :", level=2)

    # Image path from state
    img_path = state.get("test_metrics_png","None")

    # Insert image into Word
    if img_path and os.path.exists(img_path):
        document.add_picture(img_path, width=Inches(7))
    else:
        document.add_paragraph("Metrics comparison image not available.")

    document.add_paragraph("")

    # =============================
    # 4 FINAL EXECUTIVE CONCLUSION
    # =============================
    document.add_heading("4. Final Executive Conclusion", level=1)
    final_text = state.get("final_conclusion", "")
    lines = final_text.split("\n")
    for line in lines:
        line = line.strip()
        if not line:
            continue
        # Detect headings (ALL CAPS sections)
        if line.isupper() and len(line) < 80:
            document.add_heading(line.title(), level=2)
        else:
            document.add_paragraph(line)

    # =============================
    # SAVE DOCUMENT
    # =============================
    document.save(output_path)
    state["report_path"] = output_path
    return state