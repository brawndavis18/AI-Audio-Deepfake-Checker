
import gradio as gr
from detector.inference import predict_proba

def predict(file):
    if file is None:
        return "Please upload a file."
    proba = predict_proba(file.name)
    label = "AI" if proba >= 0.5 else "Human"
    return f"{label} (P(AI)={proba:.3f})"

demo = gr.Interface(
    fn=predict,
    inputs=gr.File(label="Audio or Video"),
    outputs=gr.Textbox(label="Prediction"),
    title="DeepCheck (Gradio)",
    description="Upload an audio/video file to estimate P(AI)."
)

if __name__ == "__main__":
    demo.launch()
