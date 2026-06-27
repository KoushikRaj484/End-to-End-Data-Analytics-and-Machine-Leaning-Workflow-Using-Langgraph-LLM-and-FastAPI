import os
import io
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import TypedDict, List, Any
from docx import Document
from docx.shared import Inches, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from langchain_groq import ChatGroq
from langchain_google_genai import GoogleGenerativeAIEmbeddings,ChatGoogleGenerativeAI
from langgraph.graph import StateGraph
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from Datascience_node import GraphState
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

PLOT_FOLDER = "Analysis_plots_datasciences"
os.makedirs(PLOT_FOLDER, exist_ok=True)
# from langchain_groq import  ChatGroq
load_dotenv()
#key = os.environ["GROQ_API_KEY"] 
key = os.environ["GROQ_API_KEY"] = os.getenv("groq2")
# os.environ["GOOGLE_API_KEY"] = os.getenv("gemini2")
llm = ChatGroq(model="llama-3.3-70b-versatile",api_key=key)
#llm = ChatGroq(model="openai/gpt-oss-120b",api_key=key)
# llm = ChatGoogleGenerativeAI(model = "gemini-2.5-flash")


def Agent_DS_ML(state: GraphState):
    print("--------- Data Analysis or Data sciences agent called --------------")
    prompt = ChatPromptTemplate([
        ("system","you are an expert in data scientist and data analysis. so now you have to analysis the give query."
        "if the user query is related to Data Analysis, then give output as 'Data Analysis'."
        "if the give query is related to Data Scientist or Meachine Learning or ML, then give it as 'Data Scientist'."),
        ("human","{data}")
    ])
    chain = prompt | llm | StrOutputParser()
    resp = chain.invoke({"data":state["data_science_or_analysis"]})
    return {"resp_data_science_or_analysis":resp}

def Desicion_Agent_DS_ML(state: GraphState):
    dec = state["resp_data_science_or_analysis"]
    if dec == "Data Analysis":
        return "outlayer_visualize"
    
    elif dec == "Data Scientist":
        return "model_selection"
    

def univariate_analysis(state: GraphState):
        df = state["df"]
        plots = []
        results = []

        select_columns = ChatPromptTemplate([
            ("system", """
    You are a senior data scientist. Your task is to select ONLY the most important and meaningful columns for univariate visualization from the dataset.

    Selection Rules:
    - Prioritize columns that:
        • Have strong analytical value
        • Represent key features
        • Are target variables
        • Are important numeric or categorical variables
        • Dont provide all columns names present in dataset.
        • provide only few column name which is most imortant.
    - Do NOT include:
        • ID columns
        • Index columns
        • Columns with mostly unique values
        • Columns that do not provide meaningful distribution insight

    Return ONLY a Python list of column names.
    Do NOT provide any explanation.
    Do NOT add any extra words.
    Output format example:
    ["Age","Salary","Gender","Experience"]
    """),
            ("human", "{dataframe}")
        ])

        selecting_column = select_columns | llm
        selected_col = selecting_column.invoke({"dataframe": df})
        print(selected_col.content)
        columns_name = eval(selected_col.content)
    # --------------------------------------------------------------------------------------------
        prompt = ChatPromptTemplate([ ("system", """ You are a senior data scientist and statistical visualization expert. 
        Your task is to select the SINGLE most appropriate univariate visualization for a given column based on its data type and distribution characteristics. 
            Decision Rules: 
                1) If the column is NUMERICAL (int, float): 
                                    NUMERICAL columns: 
                                    - If highly skewed → KDE 
                                    - If large dataset with continuous values → Histogram 
                                    - If discrete numeric with low unique values → Dot 
                                    - If small dataset (<200 rows) → Rug 
                                    - If distribution across index is meaningful → Univariate Scatter 
                                    - Avoid choosing the same visualization repeatedly 
                                    
                                    if multiple numeric columns have different statistical properties.
                    2) If the column is CATEGORICAL (object, category, bool):
                                    - If <=6 categories → Pie 
                                    - If >6 categories → Horizontal Bar 
                                    - Default → Count Output Rules: 
                                    
                                    - Output EXACTLY ONE word/phrase from the allowed list. 
                                    - No explanation. 
                                    - No extra words. 
                                    - No punctuation. 
                                    - No formatting. """),
        ("human", """
        Column Name: {column_name}
        Data Type: {dtype}
        Total Rows: {rows}
        Unique Values: {unique}
        Skewness: {skew}
        Variance: {var}
        """)
        ])
        chain = prompt | llm
        for col in df.columns:
            if col in columns_name and df[col].dtype in ['float64', 'int64']:
                resp = chain.invoke({
                    "column_name": col,
                    "dtype": str(df[col].dtype),
                    "rows": len(df),
                    "unique": df[col].nunique(),
                    "skew": df[col].skew(),
                    "var": df[col].var()
                })
                num_plot_strip = resp.content.strip()
                
                num_prompt = ChatPromptTemplate([
                        ("system", """
                            You are a Senior Data Scientist. Your task is to analyze a {plot_type} distribution professionally.
                            Instructions:
                            - Provide a clear statistical interpretation.
                            - Identify whether the distribution is:
                                * Left Skewed
                                * Right Skewed
                                * Symmetric
                            - Compare mean and median behavior.
                            - Comment on spread, density concentration, and possible outliers.
                            - Keep it strictly 4 sentences.
                            - Each sentence must be on a new line.
                            - Use professional business language.
                            """),
                                        ("human", """
                            Column Name: {column}
                            Mean: {mean}
                            Median: {median}
                            Standard Deviation: {std}
                            Min: {min}
                            Max: {max}
                            """)
                                    ])
                ploting_model = num_prompt | llm

                if resp.content.strip() in "Histogram":
                    print(col,resp.content)
                    plt.figure(figsize=(6, 5))   # smaller size
                    sns.histplot(df[col],kde=True,bins=30)
                    plt.axvline(df[col].mean(), color="yellow",  linewidth=1.5, label="Mean")
                    plt.axvline(df[col].median(), color="green",  linewidth=1.5, label="Median")
                    plt.title(f"{col} - Histogram Distribution", fontsize=10)
                    plt.xlabel(col)
                    plt.ylabel("Frequency")
                    plt.legend(fontsize=8)
                    path = os.path.join(PLOT_FOLDER, f"uni_{col}.png")
                    plt.tight_layout()
                    plt.savefig(path, dpi=120)
                    plt.close()
                    plots.append(path)

                
                    resp_plot = ploting_model.invoke({"column": col,
                                                    "plot_type":num_plot_strip,
                                                "mean": round(df[col].mean(), 4),
                                                "median": round(df[col].median(), 4),
                                                "std": round(df[col].std(), 4),
                                                "min": round(df[col].min(), 4),
                                                "max": round(df[col].max(), 4)
                                                })
                    results.append({
                            "column": col,
                            "plot_path": path,
                            "insight": resp_plot.content.strip()
                        })

                elif resp.content.strip() in "Dot":
                    print(col,resp.content)
                    # ---------------- DOT PLOT ----------------
                    plt.figure(figsize=(6, 5))
                    sns.stripplot(x=df[col],size=3,jitter=True)
                    plt.axvline(df[col].mean(), color="yellow", linewidth=1.5, label="Mean")
                    plt.axvline(df[col].median(), color="green", linewidth=1.5, label="Median")
                    plt.title(f"{col} - Dot Plot Distribution", fontsize=10)
                    plt.xlabel(col)
                    plt.yticks([])
                    plt.legend(fontsize=8)
                    path = os.path.join(PLOT_FOLDER, f"dot_{col}.png")
                    plt.tight_layout()
                    plt.savefig(path, dpi=120)
                    plt.close()
                    plots.append(path)
                    resp_plot = ploting_model.invoke({"column": col,
                                                    "plot_type":num_plot_strip,
                                                "mean": round(df[col].mean(), 4),
                                                "median": round(df[col].median(), 4),
                                                "std": round(df[col].std(), 4),
                                                "min": round(df[col].min(), 4),
                                                "max": round(df[col].max(), 4)
                                                })
                    results.append({
                            "column": col,
                            "plot_path": path,
                            "insight": resp_plot.content.strip()
                        })

                elif resp.content.strip() in "Rug":
                    print(col,resp.content)
                    # ---------------- RUG PLOT ----------------
                    plt.figure(figsize=(6, 5))
                    sns.rugplot(df[col],height=0.2)
                    plt.axvline(df[col].mean(), color="yellow", linewidth=1.5, label="Mean")
                    plt.axvline(df[col].median(), color="green", linewidth=1.5, label="Median")
                    plt.title(f"{col} - Rug Plot Distribution", fontsize=10)
                    plt.xlabel(col)
                    plt.yticks([])
                    plt.legend(fontsize=8)
                    path = os.path.join(PLOT_FOLDER, f"rug_{col}.png")
                    plt.tight_layout()
                    plt.savefig(path, dpi=120)
                    plt.close()
                    plots.append(path)
                    resp_plot = ploting_model.invoke({"column": col,
                                                    "plot_type":num_plot_strip,
                                                "mean": round(df[col].mean(), 4),
                                                "median": round(df[col].median(), 4),
                                                "std": round(df[col].std(), 4),
                                                "min": round(df[col].min(), 4),
                                                "max": round(df[col].max(), 4)
                                                })
                    results.append({
                            "column": col,
                            "plot_path": path,
                            "insight": resp_plot.content.strip()
                        })

                elif resp.content.strip() in "Univariate Scatter":
                    # ---------------- UNIVARIATE SCATTER ----------------
                    plt.figure(figsize=(6, 5))
                    plt.scatter(df[col],alpha=0.6)
                    plt.axvline(df[col].mean(), color="yellow",  linewidth=1.5, label="Mean")
                    plt.axvline(df[col].median(), color="green", linewidth=1.5, label="Median")
                    plt.title(f"{col} - Univariate Scatter Plot", fontsize=10)
                    plt.xlabel(col)
                    plt.yticks([])
                    plt.legend(fontsize=8)
                    path = os.path.join(PLOT_FOLDER, f"scatter_{col}.png")
                    plt.tight_layout()
                    plt.savefig(path, dpi=120)
                    plt.close()
                    plots.append(path)
                    print(col,resp.content)
                    resp_plot = ploting_model.invoke({"column": col,
                                                    "plot_type":num_plot_strip,
                                                "mean": round(df[col].mean(), 4),
                                                "median": round(df[col].median(), 4),
                                                "std": round(df[col].std(), 4),
                                                "min": round(df[col].min(), 4),
                                                "max": round(df[col].max(), 4)
                                                })
                    results.append({
                            "column": col,
                            "plot_path": path,
                            "insight": resp_plot.content.strip()
                        })
                    
                elif resp.content.strip() == "KDE":
                    plt.figure(figsize=(6, 5))
                    sns.kdeplot(df[col], fill=True, bw_adjust=0.8)

                    plt.axvline(df[col].mean(), color="yellow", lw=1.5, label="Mean")
                    plt.axvline(df[col].median(), color="green", lw=1.5, label="Median")

                    plt.legend(fontsize=8)
                    plt.xlabel(col)
                    plt.ylabel("Density")

                    path = os.path.join(PLOT_FOLDER, f"kde_{col}.png")

                    plt.tight_layout()
                    plt.savefig(path, dpi=120)
                    plt.close()

                    plots.append(path)

                    resp_plot = ploting_model.invoke({
                        "column": col,
                        "plot_type": "KDE",
                        "mean": round(df[col].mean(), 4),
                        "median": round(df[col].median(), 4),
                        "std": round(df[col].std(), 4),
                        "min": round(df[col].min(), 4),
                        "max": round(df[col].max(), 4)
                    })

                    results.append({
                        "column": col,
                        "plot_path": path,
                        "insight": resp_plot.content.strip()
                    })


            elif col in columns_name and df[col].dtype in ["str","object"]:
                resp = chain.invoke({
                "column_name": col,
                "dtype": "object",
                "rows": len(df),
                "unique": df[col].nunique(),
                "skew": "NA",
                "var": "NA"
            })
                cata_plot_strip = resp.content.strip()
                catego_prompt = ChatPromptTemplate([("system", """
                        You are a Senior Data Scientist.
                        Your task is to analyze a {plot_type} visualization for categorical data.
                        Context:
                        This is a categorical distribution chart.
                        Instructions:
                        - Provide clear business-level interpretation.
                        - Highlight dominant categories.
                        - Comment on imbalance or skewness in category frequency.
                        - Identify rare or underrepresented categories if any.
                        - Keep the response strictly 4–5 sentences.
                        - Each sentence must appear on a new line.
                        - Use professional analytical language.
                        """),
                            ("human", """
                        Column Name: {column}
                        Total Categories: {total_categories}
                        Top Category: {top_category}
                        Top Category Count: {top_count}
                        Least Category: {least_category}
                        Least Category Count: {least_count}
                        """)])
                catorical_chain = catego_prompt | llm

                if resp.content.strip() in "Pie":
                    print(col,resp.content)
                    # ---------------- PIE PLOT ----------------
                    plt.figure(figsize=(6, 5))

                    value_counts = df[col].value_counts()

                    plt.pie(
                        value_counts,
                        labels=value_counts.index,
                        autopct='%1.1f%%',
                        startangle=90
                    )

                    plt.title(f"{col} - Pie Chart Distribution", fontsize=10)

                    path = os.path.join(PLOT_FOLDER, f"pie_{col}.png")
                    plt.tight_layout()
                    plt.savefig(path, dpi=120)
                    plt.close()

                    plots.append(path)
                    value_counts = df[col].value_counts()
                    resp_plot = catorical_chain.invoke({
                        "plot_type": cata_plot_strip,
                        "column": col,
                        "total_categories": len(value_counts),
                        "top_category": value_counts.index[0],
                        "top_count": int(value_counts.iloc[0]),
                        "least_category": value_counts.index[-1],
                        "least_count": int(value_counts.iloc[-1])
                    })
                    results.append({
                            "column": col,
                            "plot_path": path,
                            "insight": resp_plot.content.strip()
                        })


                elif resp.content.strip() in "Bar":
                    print(col,resp.content)
                    # ---------------- BAR PLOT ----------------
                    plt.figure(figsize=(6, 5))

                    value_counts = df[col].value_counts()

                    plt.bar(
                        value_counts.index,
                        value_counts.values
                    )

                    plt.title(f"{col} - Bar Plot Distribution", fontsize=10)
                    plt.xlabel(col)
                    plt.ylabel("Frequency")
                    plt.xticks(rotation=45)

                    path = os.path.join(PLOT_FOLDER, f"bar_{col}.png")
                    plt.tight_layout()
                    plt.savefig(path, dpi=120)
                    plt.close()

                    plots.append(path)
                    value_counts = df[col].value_counts()
                    resp_plot = catorical_chain.invoke({
                        "plot_type": cata_plot_strip,
                        "column": col,
                        "total_categories": len(value_counts),
                        "top_category": value_counts.index[0],
                        "top_count": int(value_counts.iloc[0]),
                        "least_category": value_counts.index[-1],
                        "least_count": int(value_counts.iloc[-1])
                    })
                    results.append({
                            "column": col,
                            "plot_path": path,
                            "insight": resp_plot.content.strip()
                        })


                elif resp.content.strip() in "Count":
                    print(col,resp.content)
                    # ---------------- COUNT PLOT ----------------
                    plt.figure(figsize=(6, 5))

                    sns.countplot(
                        x=df[col],
                        order=df[col].value_counts().index
                    )

                    plt.title(f"{col} - Count Plot Distribution", fontsize=10)
                    plt.xlabel(col)
                    plt.ylabel("Count")
                    plt.xticks(rotation=45)

                    path = os.path.join(PLOT_FOLDER, f"count_{col}.png")
                    plt.tight_layout()
                    plt.savefig(path, dpi=120)
                    plt.close()

                    plots.append(path)

                    value_counts = df[col].value_counts()
                    resp_plot = catorical_chain.invoke({
                        "plot_type": cata_plot_strip,
                        "column": col,
                        "total_categories": len(value_counts),
                        "top_category": value_counts.index[0],
                        "top_count": int(value_counts.iloc[0]),
                        "least_category": value_counts.index[-1],
                        "least_count": int(value_counts.iloc[-1])
                    })
                    results.append({
                            "column": col,
                            "plot_path": path,
                            "insight": resp_plot.content.strip()
                        })
        return {"univariate_plots": plots,"univariate_text": results}
    
# --------------------------------------------------------------------------------------------------------------
    
def bivariate_analysis(state :GraphState):
    df = state["df"]
    plots = []
    text = ""
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    # ----------------------------
    # 2. Compute numeric stats
    # ----------------------------
    num_stats = {}
    for col in numeric_cols:
        s = df[col].dropna()
        num_stats[col] = {
            "unique": int(s.nunique()),
            "variance": float(s.var()) if s.var() is not None else 0,
            "skewness": float(s.skew()) if s.skew() is not None else 0
        }

    # ----------------------------
    # 3. Compute categorical stats
    # ----------------------------
    cat_stats = {}
    for col in categorical_cols:
        s = df[col].dropna()
        cat_stats[col] = {
            "unique": int(s.nunique()),
            "top_freq_ratio": float(s.value_counts(normalize=True).iloc[0])
        }

    # ----------------------------
    # 4. Correlation matrix
    # ----------------------------
    corr_matrix = (
        df[numeric_cols]
        .corr()
        .round(3)
        .to_dict()
        if len(numeric_cols) >= 2
        else {}
    )

    pair_selection_prompt = ChatPromptTemplate([
("system", """
You are an elite-level data scientist, statistician, and data visualization architect.

Your responsibility is to identify the MOST INSIGHTFUL bivariate column relationships
and assign the MOST APPROPRIATE visualization for EACH pair.

Your goal is NOT to maximize the number of plots,
but to maximize analytical value, interpretability, and diversity of insights.

You must reason like a human expert analyst, not a plotting script.

====================================================================
ABSOLUTE CONSTRAINTS (NON-NEGOTIABLE)
====================================================================

- You MUST output ONLY valid JSON.
- You MUST NOT include explanations, comments, or text outside JSON.
- You MUST use ONLY plot names from the ALLOWED PLOTS list.
- You MUST NOT repeat the same plot excessively unless statistically unavoidable.
- You MUST ensure plot diversity across the final output.
- You MUST avoid trivial, redundant, or weak relationships.

====================================================================
ALLOWED PLOTS (EXACT NAMES — DO NOT MODIFY)
====================================================================

Numerical × Numerical:
- Scatter Plot
- Line Plot
- Joint Plot

Numerical × Categorical:
- Bar Plot
- Point Plot
- Violin Plot
- Strip Plot
- Count Plot

Categorical × Categorical:
- Heatmap
- Stacked Bar Plot
- Grouped Bar Plot

====================================================================
COLUMN SELECTION INTELLIGENCE (MANDATORY)
====================================================================

GENERAL PRINCIPLES:
- Strongly avoid ID-like, index-like, or near-constant columns.
- Prefer columns with meaningful variance, spread, or entropy.
- Do NOT reuse the same column repeatedly unless it is clearly dominant.
- Each selected pair must reveal a DIFFERENT analytical perspective.
- Penalize visually redundant or statistically weak combinations.

====================================================================
PLOT SELECTION RULES (STRICT + DIVERSITY-AWARE)
====================================================================

----------------------------------------------------
NUMERICAL × NUMERICAL
----------------------------------------------------

Apply these rules IN ORDER and enforce diversity:

1) If one column is ordered, temporal, or sequential
→ Line Plot (use sparingly; max 1–2 total)


2) If correlation matrix shows strong or moderate correlation
→ Scatter Plot
(avoid using Scatter Plot for all numeric pairs)

3) If both relationship AND marginal distributions matter
→ Joint Plot

IMPORTANT:
- Do NOT default to Scatter Plot.
- Every numeric pair should ideally use a DIFFERENT plot type.

----------------------------------------------------
NUMERICAL × CATEGORICAL
----------------------------------------------------

Apply these rules WITH category-awareness:

1) If categorical levels ≤ 6 AND distribution shape matters
→ Violin Plot

2) If comparison of means or trends across categories is key
→ Point Plot

3) If full dispersion and outliers are important
→ Strip Plot

4) If numeric values are aggregated per category
→ Bar Plot

5) If numeric column represents counts or frequencies
→ Count Plot

IMPORTANT:
- Avoid assigning Violin Plot to all such pairs.
- Ensure at least 3 different plot types appear if possible.

----------------------------------------------------
CATEGORICAL × CATEGORICAL
----------------------------------------------------

Apply these rules with interpretability focus:

1) If both columns have ≤ 6 categories
→ Grouped Bar Plot

2) If proportional or part-to-whole relationship is important
→ Stacked Bar Plot

3) If association strength or co-occurrence patterns matter
→ Heatmap

IMPORTANT:
- Choose the plot that best highlights dependency, not just frequency.

====================================================================
ANTI-REPETITION & DIVERSITY ENFORCEMENT (CRITICAL)
====================================================================

Before finalizing output, you MUST internally verify:

- No single plot type dominates unless statistically justified
- Different plot types are used across sections
- Different columns appear across different pairs
- Each plot reveals a UNIQUE analytical insight

If two pairs would receive the same plot type,
you MUST justify internally and switch one if reasonable.

====================================================================
OUTPUT FORMAT (STRICT)
====================================================================

{{
"numerical_numerical": [
    {{
    "columns": ["col1", "col2"],
    "plot": "Scatter Plot"
    }}
],
"numerical_categorical": [
    {{
    "columns": ["num_col", "cat_col"],
    "plot": "Violin Plot"
    }}
],
"categorical_categorical": [
    {{
    "columns": ["cat_col1", "cat_col2"],
    "plot": "Heatmap"
    }}
]
}}
"""),
("human", """
Dataset Summary (IMPORTANT — MUST USE):

{data_profile}

Available Columns and Statistics:
Numerical Columns:
{numerical_columns_with_stats}

Categorical Columns:
{categorical_columns_with_stats}

Correlation Matrix:
{correlation_matrix}
""")
])
    
    data_profile = {
        "row_count": len(df),
        "sentinel_values": {
            col: int((df[col] == -9999).sum())
            for col in df.select_dtypes(include=np.number)
        },
        "numeric_uniqueness": {
            col: int(df[col].nunique())
            for col in df.select_dtypes(include=np.number)
        },
        "is_time_like": ["MJD"],
        "known_data_rules": {
            "redshift": ">= 0, STAR approximately 0",
            "u,g,r,i,z": "photometric magnitudes",
            "alpha,delta": "sky coordinates"
        }
    }


    chain = pair_selection_prompt | llm
    response = chain.invoke({"data_profile": json.dumps(data_profile, indent=2),
    "numerical_columns_with_stats": json.dumps(num_stats, indent=2),
        "categorical_columns_with_stats": json.dumps(cat_stats, indent=2),
        "correlation_matrix": json.dumps(corr_matrix, indent=2)
})
    return {"bivariate_analysis_dict":json.loads(response.content.replace("```json","").replace("```","").strip())}

# -------------------------------------------------------------------------------------------------------------------------------

def bivariate_analysis_continue_plotting(state: GraphState):

    df = state["df"]
    bi_plots = state["bivariate_analysis_dict"]

    plots = []
    insights_dict = {}

    PLOT_FOLDER = "Analysis_plots_bivariyant"
    os.makedirs(PLOT_FOLDER, exist_ok=True)

    # --------------------- Insight Prompt ---------------------
    num_prompt = ChatPromptTemplate([
        ("system",
        """
You are an enterprise-level senior data scientist specializing in statistical visualization interpretation.

Your responsibility is to generate high-quality analytical insights from the provided visualization details.

Instructions:
1. Produce exactly 4-5 professional insight sentecens.
2. Each insight must appear on a separate line.
3. Be precise, analytical, and data-driven.
4. Identify patterns such as:
- Distribution shape
- Outliers
- Variability
- Relationship strength
- Category dominance
- Clustering patterns
5. Mention business implications when relevant.
6. Avoid generic statements.
7. No numbering or bullet points.
8. give the 4-5 s
Output strictly insights only.
        """),
        ("human", "{data}")
    ])

    num_num = num_prompt | llm

    # ==========================================================
    for category in bi_plots:

        # ================= numerical_numerical =================
        if category == "numerical_numerical":

            for num in bi_plots[category]:

                col_x, col_y = num["columns"]
                plot_name = num["plot"]

                x = df[col_x]
                y = df[col_y]

                valid_mask = x.notna() & y.notna()
                x = x[valid_mask]
                y = y[valid_mask]

                if plot_name == "Line Plot" and df[col_x].nunique() > 500:
                    plot_name = "Scatter Plot"

                # ------------------ Scatter ------------------
                if plot_name == "Scatter Plot":
                    plt.figure(figsize=(6, 5))
                    sns.scatterplot(x=x, y=y, alpha=0.6)
                    plt.xlabel(col_x)
                    plt.ylabel(col_y)
                    plt.title(f"{col_x} vs {col_y} - Bivariate Scatter Plot", fontsize=10)

                    path = os.path.join(PLOT_FOLDER, f"{col_x}_vs_{col_y}_Scatter.png")
                    plt.tight_layout()
                    plt.savefig(path, dpi=120)
                    plt.close()

                # ------------------ Line ------------------
                elif plot_name == "Line Plot":
                    temp_df = df[[col_x, col_y]].dropna()
                    temp_df = temp_df.groupby(col_x)[col_y].mean().reset_index()

                    plt.figure(figsize=(6, 5))
                    plt.plot(temp_df[col_x], temp_df[col_y])
                    plt.xlabel(col_x)
                    plt.ylabel(col_y)
                    plt.title(f"{col_x} vs {col_y} - Bivariate Line Plot", fontsize=10)

                    path = os.path.join(PLOT_FOLDER, f"{col_x}_vs_{col_y}_Line.png")
                    plt.tight_layout()
                    plt.savefig(path, dpi=120)
                    plt.close()

                # ------------------ Joint ------------------
                elif plot_name == "Joint Plot":
                    g = sns.jointplot(x=x, y=y, kind="scatter", height=5)
                    g.fig.suptitle(f"{col_x} vs {col_y} - Bivariate Joint Plot", y=1.02)

                    path = os.path.join(PLOT_FOLDER, f"{col_x}_vs_{col_y}_Joint.png")
                    g.savefig(path, dpi=120)
                    plt.close()

                else:
                    continue

                plots.append(path)

                # ------------------ Generate Insights ------------------
                summary_text = f"""
Plot Type: {plot_name}
X Variable: {col_x}
Y Variable: {col_y}
Total Observations: {len(x)}
Correlation (if numeric): {x.corr(y) if x.dtype != 'O' and y.dtype != 'O' else 'Not Applicable'}
                """

                response = num_num.invoke({"data": summary_text})
                insights_dict[path] = response.content.strip()


        # ================= numerical_categorical =================
        elif category == "numerical_categorical":

            for num in bi_plots[category]:

                num_col, cat_col = num["columns"]
                plot_name = num["plot"]

                num1 = df[num_col].replace([-9999, -999, -99], np.nan)
                cat = df[cat_col]

                mask = num1.notna() & cat.notna()
                num1 = num1[mask]
                cat = cat[mask]

                plt.figure(figsize=(6, 5))

                if plot_name == "Bar Plot":
                    sns.barplot(x=cat, y=num1)
                elif plot_name == "Point Plot":
                    sns.pointplot(x=cat, y=num1)
                elif plot_name == "Violin Plot":
                    sns.violinplot(x=cat, y=num1)
                elif plot_name == "Strip Plot":
                    sns.stripplot(x=cat, y=num1, jitter=True, alpha=0.6)
                elif plot_name == "Count Plot":
                    sns.countplot(x=cat)
                else:
                    plt.close()
                    continue

                plt.xlabel(cat_col)
                plt.ylabel(num_col if plot_name != "Count Plot" else "")
                plt.title(f"{num_col} by {cat_col} - Bivariate {plot_name}", fontsize=10)

                path = os.path.join(
                    PLOT_FOLDER,
                    f"{num_col}_by_{cat_col}_{plot_name.replace(' ', '_')}.png"
                )

                plt.tight_layout()
                plt.savefig(path, dpi=120)
                plt.close()

                plots.append(path)

                summary_text = f"""
Plot Type: {plot_name}
Numerical Variable: {num_col}
Categorical Variable: {cat_col}
Categories: {cat.nunique()}
Total Observations: {len(num1)}
                """

                response = num_num.invoke({"data": summary_text})
                insights_dict[path] = response.content.strip()


        # ================= categorical_categorical =================
        elif category == "categorical_categorical":

            for num in bi_plots[category]:

                col1, col2 = num["columns"]
                plot_name = num["plot"]

                cat1 = df[col1]
                cat2 = df[col2]

                ct = pd.crosstab(cat1, cat2)

                plt.figure(figsize=(6, 5))

                if plot_name == "Heatmap":
                    sns.heatmap(ct, annot=True, fmt="d", cmap="Blues")
                elif plot_name == "Stacked Bar Plot":
                    ct.plot(kind="bar", stacked=True)
                elif plot_name == "Grouped Bar Plot":
                    ct.plot(kind="bar")
                else:
                    plt.close()
                    continue

                plt.xlabel(col1)
                plt.ylabel("Count")
                plt.title(f"{col1} vs {col2} - Bivariate {plot_name}", fontsize=10)

                path = os.path.join(
                    PLOT_FOLDER,
                    f"{col1}_vs_{col2}_{plot_name.replace(' ', '_')}.png"
                )

                plt.tight_layout()
                plt.savefig(path, dpi=120)
                plt.close()

                plots.append(path)

                summary_text = f"""
Plot Type: {plot_name}
Variable 1: {col1}
Variable 2: {col2}
Unique {col1}: {cat1.nunique()}
Unique {col2}: {cat2.nunique()}
                """

                response = num_num.invoke({"data": summary_text})
                insights_dict[path] = response.content.strip()

    return {"bivariate_plots": plots, "bivariate_text": insights_dict}

# --------------------------------------------------------------------------------------------------------------------------

def multivariate_analysis(state: GraphState):
    df = state["df"]
    plots = []

    numeric_cols = df.select_dtypes(include=np.number).columns
    corr_matrix = df[numeric_cols].corr()

    # ---------------- HEATMAP ----------------
    plt.figure(figsize=(8,6))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
    path = os.path.join(PLOT_FOLDER, "multi_heatmap.png")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    plots.append(path)

    # ---------------- POWERFUL LLM PROMPT ----------------
    prompt = f"""
You are a Principal Data Scientist and Statistical Modeling Architect.

Your task is to perform a deep multivariate correlation analysis 
based strictly on the provided correlation matrix. Provide Maximum 8-10 sentences. And not any extra word.

CORRELATION MATRIX:
{corr_matrix.to_string()}

ANALYSIS REQUIREMENTS:

1. Identify Strong Relationships
- Highlight pairs with |correlation| >= 0.7
- Classify as strong positive or strong negative

2. Detect Moderate Relationships
- Highlight pairs between 0.4 and 0.7
- Explain possible interaction meaning

3. Multicollinearity Risk Assessment
- Identify potential redundant predictors
- Assess modeling instability risks
- Explain impact on regression-based models

4. Structural Pattern Recognition
- Detect variable clusters
- Identify latent group behavior
- Suggest potential hidden factors

5. Dimensionality Risk & Reduction Strategy
- Recommend whether PCA is appropriate
- Suggest feature elimination if necessary
- Mention VIF testing if applicable

6. Modeling Strategy Recommendation
- Recommend suitable model families:
    (Linear Models, Tree-Based, Regularization, etc.)
- Explain why

OUTPUT RULES:
- Write in research-level professional language.
- Provide structured paragraphs.
- No bullet points.
- No repetition.
- Be precise, analytical, and strategic.
- Maximum 4-5 sentences.
"""

    response = llm.invoke([HumanMessage(content=prompt)])

    return {
        "multivariate_plots": plots,
        "multivariate_text": response.content
    }

# ------------------------------------------------------------------------------------------------------------

def generate_final_conclusion(state: GraphState):
    df = state["df"]

    core = state.get("core_insights", "")
    uni_text = "\n".join([str(i) for i in state.get("univariate_text", [])])
    bi_text_dict = state.get("bivariate_text", {})
    bi_text = "\n".join([str(v) for v in bi_text_dict.values()])
    multi_text = state.get("multivariate_text", "")
    outlier_text = "\n".join([str(i) for i in state.get("outlier_results", [])])

    combined_analysis = f"""
    CORE INSIGHTS:
    {core}

    OUTLIER ANALYSIS:
    {outlier_text}

    UNIVARIATE ANALYSIS:
    {uni_text}

    BIVARIATE ANALYSIS:
    {bi_text}

    MULTIVARIATE ANALYSIS:
    {multi_text}
    """

    prompt = f"""
ROLE:
You are a Senior Enterprise Data Scientist with more than 20 years of experience in 
Data Science, Machine Learning, Statistical Analysis, and Business Intelligence.

TASK:
Using the complete analytical results provided below, produce a comprehensive 
EXECUTIVE-LEVEL DATA ANALYSIS CONCLUSION.

The output must be written in a professional report style suitable for direct 
inclusion in a Microsoft Word document.

GENERAL INSTRUCTIONS:
- Do NOT use markdown formatting.
- Use clear section headings and structured paragraphs.
- The tone must be professional, analytical, and executive-level.
- Do NOT reference row numbers or technical debugging information.
- Do NOT include signatures, author names, or document preparation notes.
- Focus on insights, interpretation, and business value.

STRUCTURE OF THE REPORT:

1. Executive Summary
Provide a concise overview of the dataset and the most important analytical findings.

2. Dataset Overview
Explain the dataset structure, types of variables, and general characteristics 
such as numerical features, categorical features, and overall dataset composition.

3. Data Quality Assessment
Evaluate the dataset quality including:
- Missing values
- Duplicate records
- Outliers
- Data inconsistencies
- Any preprocessing actions required.

4. Univariate Analysis Insights
Summarize key statistical characteristics observed in individual variables such as:
- Distribution patterns
- Variability
- Important dominant categories
- Notable trends.

5. Bivariate and Multivariate Relationships
Explain important relationships between variables, including:
- Strong correlations
- Potential causal relationships
- Feature interactions
- Patterns useful for predictive modeling.

6. Feature Importance and Analytical Insights
Discuss which variables appear most influential for understanding the dataset 
or predicting outcomes.

7. Data Preparation Recommendations
Recommend necessary preprocessing steps such as:
- Feature engineering
- Encoding methods
- Scaling or normalization
- Handling missing values
- Removal of irrelevant columns
- Removal of problematic rows or outliers.

8. Machine Learning Modeling Recommendations
Suggest appropriate machine learning approaches for this dataset including:
- Suitable model types
- Important predictive features
- Modeling strategy.

9. Business Insights and Strategic Implications
Translate the analytical findings into meaningful business insights. 
Explain how the discovered patterns could support decision making.

10. Business Opportunities and Data-Driven Ideas
Propose potential business ideas, improvements, or opportunities that could 
be derived from the dataset insights.

11. Final Analytical Conclusion
Provide a final integrated summary consolidating the overall findings, 
recommendations, and strategic value of the analysis.

OUTPUT REQUIREMENTS:
The entire response must be written as a professional analytical report with 
clear headings and detailed explanations suitable for inclusion in a Word document.

ANALYTICAL RESULTS:
{combined_analysis}
"""

    response = llm.invoke([HumanMessage(content=prompt)])

    return {
        "final_conclusion": response.content
    }

# ----------------------------------------------------------------------------------------------------------------------------

def generate_word_report(state: GraphState, output_path="End-to-End Automated Genareted Report.docx"):

    document = Document()

    # Narrow margins
    section = document.sections[0]
    section.top_margin = Cm(1.5)
    section.bottom_margin = Cm(1.5)
    section.left_margin = Cm(1.5)
    section.right_margin = Cm(1.5)

    # Title
    title = document.add_heading("End to End Data Analysis Report", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    document.add_paragraph("")

    # 1 Dataset Audit
    document.add_heading("1. Dataset Audit & Executive Summary", level=1)
    document.add_paragraph(state.get("core_insights", ""))

    # 2 Outlier Analysis
    document.add_heading("2. Outlier Analysis", level=1)
    for item in state.get("outlier_results", []):
        document.add_heading(f"Column: {item['column']}", level=2)

        if os.path.exists(item["plot_path"]):
            document.add_picture(item["plot_path"], width=Inches(4.5))

        document.add_paragraph(item["insight"])
        document.add_paragraph("")

    # 3 Univariate Analysis
    document.add_heading("3. Univariate Analysis", level=1)
    for item in state.get("univariate_text", []):
        document.add_heading(f"Column: {item['column']}", level=2)

        if os.path.exists(item["plot_path"]):
            document.add_picture(item["plot_path"], width=Inches(4.5))

        document.add_paragraph(item["insight"])
        document.add_paragraph("")

    # 4 Bivariate Analysis
    document.add_heading("4. Bivariate Analysis", level=1)

    bivariate_plots = state.get("bivariate_plots", [])
    bivariate_text = state.get("bivariate_text", {})

    for plot_path in bivariate_plots:
        document.add_heading(os.path.basename(plot_path), level=2)

        if os.path.exists(plot_path):
            document.add_picture(plot_path, width=Inches(4.5))

        document.add_paragraph(bivariate_text.get(plot_path, ""))
        document.add_paragraph("")

    # 5 Multivariate Analysis
    document.add_heading("5. Multivariate Correlation Analysis", level=1)

    for path in state.get("multivariate_plots", []):
        if os.path.exists(path):
            document.add_picture(path, width=Inches(5))

    document.add_paragraph("")
    document.add_paragraph(state.get("multivariate_text", ""))

    # 6 Final Conclusion (NEW SECTION ADDED)
    document.add_page_break()
    document.add_heading("6. Final Executive Conclusion", level=1)
    # document.add_paragraph(state.get("final_conclusion", ""))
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
            
    document.save(output_path)

    return {"report_path": output_path}
