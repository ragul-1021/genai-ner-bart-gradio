## Development of a Named Entity Recognition (NER) Prototype Using a Fine-Tuned BART Model and Gradio Framework

### AIM:
To design and develop a prototype application for Named Entity Recognition (NER) by leveraging a fine-tuned BART model and deploying the application using the Gradio framework for user interaction and evaluation.

### PROBLEM STATEMENT:
To develop an NLP-based application that automatically identifies and extracts named entities such as persons, organizations, and locations from user-provided text. The application should process the input text using a pretrained BERT NER model, merge split tokens into complete entities, and display the recognized entities through an interactive Gradio interface.
### DESIGN STEPS:
STEP 1: Install and import required libraries
- Install the required Python libraries such as PyTorch, Transformers, and Gradio.
- Import the necessary modules.
- Load the pretrained dslim/bert-base-NER model using the Hugging Face pipeline() function.
- Configure the pipeline for Named Entity Recognition.
  
STEP 2:Develop the NER processing function

- Define an NER function to accept input text.
- Pass the input text to the pretrained BERT model.
- Extract entity labels, confidence scores, and character positions.
- Implement a merge_tokens() helper function to combine split tokens into complete words.
- Return the processed text and identified entities in dictionary format.
- 
STEP 3:Develop and deploy the Gradio interface

- Create an interactive interface using gr.Interface().
- Use gr.Textbox() to accept user input.
- Use gr.HighlightedText() to display recognized entities with highlighted labels.
- Add application title, description, and example sentences.
- Launch the application using demo.launch(share=True).

### PROGRAM:
```
## PROGRAM

### 1. Install Required Libraries

```python
%pip install torch transformers gradio
```

### 2. Import Libraries

```python
import gradio as gr
from transformers import pipeline
```

### 3. Load the Pretrained NER Model

```python
get_completion = pipeline(
    "ner",
    model="dslim/bert-base-NER",
    aggregation_strategy="none"
)
```

### 4. Define the NER Function

```python
def ner(input):

    output = get_completion(input)

    return {
        "text": input,
        "entities": output
    }
```

### 5. Test the NER Model

```python
text = "My name is Ragul, I am studying at Saveetha Engineering College in Chennai."

ner(text)
```

### 6. Create the Token Merging Function

```python
def merge_tokens(tokens, text):

    merged_tokens = []

    for token in tokens:

        entity = token['entity'].split('-')[-1]
        prefix = token['entity'].split('-')[0]

        if (
            merged_tokens
            and merged_tokens[-1]['entity'] == entity
            and (
                prefix == 'I'
                or token['start'] == merged_tokens[-1]['end']
            )
        ):

            last_token = merged_tokens[-1]

            last_token['end'] = token['end']

            last_token['word'] = text[
                last_token['start']:token['end']
            ]

            last_token['score'] = (
                last_token['score'] + token['score']
            ) / 2

        else:

            merged_tokens.append({
                'entity': entity,
                'word': text[token['start']:token['end']],
                'start': token['start'],
                'end': token['end'],
                'score': token['score']
            })

    return merged_tokens
```

### 7. Update the NER Function

```python
def ner(input):

    output = get_completion(input)

    merged_tokens = merge_tokens(output, input)

    return {
        "text": input,
        "entities": merged_tokens
    }
```

### 8. Create the Gradio Interface

```python
gr.close_all()

demo = gr.Interface(
    fn=ner,

    inputs=[
        gr.Textbox(
            label="Enter your text",
            placeholder="My name is Ragul and I live in Chennai...",
            lines=3
        )
    ],

    outputs=[
        gr.HighlightedText(
            label="Detected Entities",
            show_legend=True
        )
    ],

    title="My Named Entity Recognition App",

    description="Identify people, organizations and locations using BERT!",

    allow_flagging="never",

    examples=[
        "My name is Ragul and I live in Chennai.",
        "Google was founded by Larry Page and Sergey Brin.",
        "Microsoft is headquartered in Redmond.",
        "Elon Musk founded SpaceX in the United States."
    ]
)
```

### 9. Launch the Application

```python
demo.launch(share=True)
```

### OUTPUT:
<img width="1920" height="1080" alt="image" src="https://github.com/user-attachments/assets/dbbdca11-d057-417c-af14-a34ce66aea95" />


### RESULT:
Thus, a prototype Named Entity Recognition application was successfully developed using the Hugging Face BERT NER model and Gradio framework. The application identifies and extracts named entities such as persons, organizations, and locations from input text, merges split tokens, and displays the results through an interactive web interface.
