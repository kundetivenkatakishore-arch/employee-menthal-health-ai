import gradio as gr
import pandas as pd
import joblib
import numpy as np

# Load model
model = joblib.load("employee_model.pkl")

def predict(
    Timestamp, Age, Gender, Country, state,
    self_employed, family_history, work_interfere,
    no_employees, remote_work, tech_company,
    benefits, care_options, wellness_program,
    seek_help, anonymity, leave,
    mental_health_consequence,
    phys_health_consequence,
    coworkers, supervisor,
    mental_health_interview,
    phys_health_interview,
    mental_vs_physical,
    obs_consequence,
    comments
):

    try:
        data = pd.DataFrame([[
            Timestamp, Age, Gender, Country, state,
            self_employed, family_history, work_interfere,
            no_employees, remote_work, tech_company,
            benefits, care_options, wellness_program,
            seek_help, anonymity, leave,
            mental_health_consequence,
            phys_health_consequence,
            coworkers, supervisor,
            mental_health_interview,
            phys_health_interview,
            mental_vs_physical,
            obs_consequence,
            comments
        ]])

        # convert all to numeric if possible
        for col in data.columns:
            data[col] = pd.factorize(data[col])[0]

        pred = model.predict(data)[0]

        if pred == 1:
            return "⚠️ Needs Mental Health Treatment"
        else:
            return "✅ No Immediate Treatment Indicated"

    except Exception as e:
        return f"Error: {str(e)}"


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Textbox(label="Timestamp"),
        gr.Number(label="Age"),
        gr.Textbox(label="Gender"),
        gr.Textbox(label="Country"),
        gr.Textbox(label="State"),
        gr.Textbox(label="Self Employed"),
        gr.Textbox(label="Family History"),
        gr.Textbox(label="Work Interfere"),
        gr.Textbox(label="No Employees"),
        gr.Textbox(label="Remote Work"),
        gr.Textbox(label="Tech Company"),
        gr.Textbox(label="Benefits"),
        gr.Textbox(label="Care Options"),
        gr.Textbox(label="Wellness Program"),
        gr.Textbox(label="Seek Help"),
        gr.Textbox(label="Anonymity"),
        gr.Textbox(label="Leave"),
        gr.Textbox(label="Mental Health Consequence"),
        gr.Textbox(label="Physical Health Consequence"),
        gr.Textbox(label="Coworkers"),
        gr.Textbox(label="Supervisor"),
        gr.Textbox(label="Mental Health Interview"),
        gr.Textbox(label="Physical Health Interview"),
        gr.Textbox(label="Mental vs Physical"),
        gr.Textbox(label="Observed Consequence"),
        gr.Textbox(label="Comments")
    ],
    outputs="text",
    title="Mental Health Risk Prediction"
)

if __name__ == "__main__":
    demo.launch()