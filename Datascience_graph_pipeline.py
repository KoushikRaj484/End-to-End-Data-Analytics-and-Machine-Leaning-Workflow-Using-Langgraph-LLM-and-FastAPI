from langgraph.graph  import StateGraph,START,END

from DataAnalysis_node import univariate_analysis, bivariate_analysis, bivariate_analysis_continue_plotting
from DataAnalysis_node import multivariate_analysis, generate_final_conclusion, generate_word_report
from DataAnalysis_node import Agent_DS_ML, Desicion_Agent_DS_ML

from Datascience_node import data_loader, GraphState, data_understanding, missing_handler, outlier_and_visualization, Model_selection
from Datascience_node import extracting_Encoding_featureScale_data, agent_encoding, decision_agent_encoding, Encoding_tool
from Datascience_node import selecting_training_columns, agent_feature_scale, decision_agent_feature_scale, Feature_scaling
from Datascience_node import Agent_model_selection, decision_agent_selection, classification, regression, model_train_classification
from Datascience_node import selected_model_training_classification, model_train_regression, selected_model_training_regression
from Datascience_node import final_conclusion_node, generate_machine_model_word_report


class Graph:
    def __init__(self):
        # Compile the graph once when the class is initialized
        self.app1 = self.build_graph()
    def build_graph(self):
        graph = StateGraph(GraphState)

        graph.add_node("data_load", data_loader)
        graph.add_node("data_understanding", data_understanding)
        graph.add_node("missing_handler", missing_handler)
        graph.add_node("outlier_and_visualization", outlier_and_visualization)


        # ---------------- Data Analytics ----------------
        graph.add_node("univariate_analysis", univariate_analysis)
        graph.add_node("bivariate_analysis", bivariate_analysis)
        graph.add_node("bivariate_plot", bivariate_analysis_continue_plotting)
        graph.add_node("multivariate_analysis", multivariate_analysis)
        graph.add_node("conclusion", generate_final_conclusion)
        graph.add_node("document", generate_word_report)


        graph.add_node("Agent_DS_ML", Agent_DS_ML)

        # ---------------- Data Science ----------------
        graph.add_node("model_selection", Model_selection)
        graph.add_node("encoding_featurescale_data", extracting_Encoding_featureScale_data)

        graph.add_node("agent_encoding", agent_encoding)
        graph.add_node("Encoding_tool", Encoding_tool)

        graph.add_node("selecting_training_columns", selecting_training_columns)

        graph.add_node("agent_feature_scale", agent_feature_scale)
        graph.add_node("Feature_scaling", Feature_scaling)

        graph.add_node("Agent_model_selection", Agent_model_selection)

        graph.add_node("classification", classification)
        graph.add_node("regression", regression)

        graph.add_node("model_train_classification", model_train_classification)
        graph.add_node("model_train_regression", model_train_regression)

        graph.add_node("selected_model_training_classification", selected_model_training_classification)
        graph.add_node("selected_model_training_regression", selected_model_training_regression)


        graph.add_node("final_conclusion_node", final_conclusion_node)
        graph.add_node("generate_machine_model_word_report", generate_machine_model_word_report)
        # ---------------- Graph Flow ----------------

        graph.add_edge(START, "data_load")
        graph.add_edge("data_load", "data_understanding")
        graph.add_edge("data_understanding", "missing_handler")
        graph.add_edge("missing_handler", "outlier_and_visualization")

        graph.add_edge("outlier_and_visualization", "Agent_DS_ML")

        # -------- Agent Decision --------
        graph.add_conditional_edges(
            "Agent_DS_ML",
        Desicion_Agent_DS_ML,
            {
                "outlayer_visualize": "univariate_analysis",
                "model_selection": "model_selection"
            }
        )

        # ---------------- Data Analysis Workflow ----------------
        graph.add_edge("univariate_analysis", "bivariate_analysis")
        graph.add_edge("bivariate_analysis", "bivariate_plot")
        graph.add_edge("bivariate_plot", "multivariate_analysis")
        graph.add_edge("multivariate_analysis", "conclusion")
        graph.add_edge("conclusion", "document")

        graph.set_finish_point("document")


        # ---------------- Data Science Workflow ----------------

        graph.add_edge("model_selection", "encoding_featurescale_data")
        graph.add_edge("encoding_featurescale_data", "agent_encoding")

        graph.add_conditional_edges(
            "agent_encoding",
            decision_agent_encoding,
            {
                "encoding_tool": "Encoding_tool",
                "select_train_columns": "selecting_training_columns"
            }
        )

        graph.add_edge("Encoding_tool", "selecting_training_columns")

        graph.add_edge("selecting_training_columns", "agent_feature_scale")

        graph.add_conditional_edges(
            "agent_feature_scale",
            decision_agent_feature_scale,
            {
                "feature_scale_tool": "Feature_scaling",
                "agent_model_selection": "Agent_model_selection"
            }
        )

        graph.add_edge("Feature_scaling", "Agent_model_selection")

        graph.add_conditional_edges(
            "Agent_model_selection",
            decision_agent_selection,
            {
                "classification": "classification",
                "regression": "regression"
            }
        )

        # ---------------- Classification Flow ----------------

        graph.add_edge("classification", "model_train_classification")
        graph.add_edge("model_train_classification", "selected_model_training_classification")
        graph.add_edge("selected_model_training_classification","final_conclusion_node")

        # ---------------- Regression Flow ----------------
        graph.add_edge("regression", "model_train_regression")
        graph.add_edge("model_train_regression", "selected_model_training_regression")
        graph.add_edge("selected_model_training_regression","final_conclusion_node")

        # ---------------- Join Node ----------------

        #graph.add_edge("automl_model_comparison_classification", "final_conclusion_node")
        #graph.add_edge("automl_model_comparison_regression", "final_conclusion_node")

        graph.add_edge("final_conclusion_node", "generate_machine_model_word_report")

        graph.add_edge("generate_machine_model_word_report", END)

        self.app1 = graph.compile()
        return self.app1