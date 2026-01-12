# Italian Agenda Text Classifier 📅🤖

This project implements a multi-class text classifier for the Italian language, designed for the query preprocessing phase of an "agenda" chatbot. The system distinguishes between generic user prompts and specific calendar-related operations.

## Setup and use

To use the notebook file "Agenda_text_classifier.ipynb" i advise you to open it with Google Colab (where the project was developed) otherwise, if used in local, some libraries are needed or even dont needed to reinstall. Please remember in any 
case that the folder/file paths inside the notebook have to be reviewed. 

You can download the trained model weights and configuration files from the [latest release](link-alla-tua-pagina-release).

| File | Download Link |
| :--- | :--- |
| Full Checkpoint | [Download .zip](link-al-codice-sorgente-zip) |

For the first model there is the load function "from_pretrained()" from Hugging Face interface to use the model. For the second model, there is a customize function called "predict_w2v()" to use the model and to load the model is necessary execute the following piece of code:

"""
HIDDEN_DIM = 128
OUTPUT_DIM = 5  # the 5 classes
N_LAYERS = 2    # we use 2 layers to make the model 'deeper'

# instance of the model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model_lstm_w2v_agenda_classifier_loaded = IntentClassifierLSTM(embedding_tensor, HIDDEN_DIM, OUTPUT_DIM, N_LAYERS)
model_lstm_w2v_agenda_classifier_loaded =model_lstm_w2v_agenda_classifier_loaded.to(device)
# it load the dictionary with the weights inside the model
model_lstm_w2v_agenda_classifier_loaded.load_state_dict(torch.load(os.path.join(relative_path, 'model_lstm_w2v_agenda_classifier.pth'), map_location=device))
model_lstm_w2v_agenda_classifier_loaded.eval() # set the model to evaluation mode
"""

This should be enough to use the model and experiment with it!

## Critical Analysis

Data Augmentation Impact: Interestingly, data augmentation did not improve the Word2Vec + LSTM model. It appeared to introduce noise that obfuscated underlying patterns rather than clarifying them.

Representation Bias: Manual testing revealed that certain keywords trigger incorrect labels. This suggests an oversampling of specific linguistic patterns in certain classes, which could be resolved by further diversifying the "General prompt" class.

For more details please read the pdf "Final report.pdf"