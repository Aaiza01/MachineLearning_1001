# 1. Import libraries and fix the random seed
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from tensorflow.keras.datasets import imdb
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Embedding, SimpleRNN, GRU, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
 
tf.keras.utils.set_random_seed(42)   # same results every run
# 2. Load the IMDB data (25,000 train + 25,000 test reviews)
vocab_size = 10000
max_length = 200
(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=vocab_size)
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
 
# 3. Pad or cut every review to 200 tokens, then hold out validation data
X_train = pad_sequences(X_train, maxlen=max_length, padding='post')
X_test = pad_sequences(X_test, maxlen=max_length, padding='post')
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)
print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Testing shape:", X_test.shape)

# 4. One function builds any of the three models
def build_model(model_type):
    model = Sequential()
    model.add(Input(shape=(max_length,), dtype='int32'))
    model.add(Embedding(vocab_size, 64, mask_zero=True))
    if model_type == "SimpleRNN":
        model.add(SimpleRNN(64)) #64 recurrent units 
    elif model_type == "GRU":
        model.add(GRU(64))
    elif model_type == "LSTM":
        model.add(LSTM(64))
    else:
        raise ValueError("Unknown model type")
    model.add(Dropout(0.3))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

# 5. Train each model on its own and test it on the unseen test set
models = {}
histories = {}
results = []
for name in ["SimpleRNN", "GRU", "LSTM"]:
    print("\nTraining:", name)
    model = build_model(name)
    early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    history = model.fit(X_train, y_train, epochs=15, batch_size=64,
                        validation_data=(X_val, y_val), callbacks=[early_stop], verbose=1)
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    models[name] = model
    histories[name] = history
    results.append({"Model": name, "Test Loss": loss, "Test Accuracy (%)": accuracy * 100})
# 6. Compare the models
results_df = pd.DataFrame(results)
print(results_df.round(4).to_string(index=False))
plt.bar(results_df['Model'], results_df['Test Accuracy (%)'])
plt.title('SimpleRNN vs GRU vs LSTM')
plt.ylabel('Test Accuracy (%)')
plt.ylim(0, 100)
plt.show()
 
# 7. Training and validation curves for each model
for name, history in histories.items():
    for metric in ['accuracy', 'loss']:
        plt.figure(figsize=(7, 4))
        plt.plot(history.history[metric], label='Training')
        plt.plot(history.history['val_' + metric], label='Validation')
        plt.title(name + ' ' + metric.capitalize())
        plt.xlabel('Epoch')
        plt.ylabel(metric.capitalize())
        plt.legend()
        plt.show()
# 8. Precision, recall, F1 and confusion matrix for each model
for name, model in models.items():
    y_pred = (model.predict(X_test, verbose=0) >= 0.5).astype(int).ravel()
    print("\nClassification Report:", name)
    print(classification_report(y_test, y_pred, labels=[0, 1],
                                target_names=['Negative', 'Positive'], zero_division=0))
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Negative', 'Positive'], yticklabels=['Negative', 'Positive'])
    plt.title(name + ' Confusion Matrix')
    plt.xlabel('Predicted Sentiment')
    plt.ylabel('Actual Sentiment')
    plt.show()

# 9. Turn new text into word numbers and predict
word_index = imdb.get_word_index()
def predict_sentiment(text, model):
    words = tf.keras.preprocessing.text.text_to_word_sequence(text)
    sequence = [1]                                  # 1 = start token
    for word in words:
        index = word_index.get(word, 0) + 3
        if index >= vocab_size or word not in word_index:
            index = 2                               # 2 = unknown word
        sequence.append(index)
    padded = pad_sequences([sequence], maxlen=max_length, padding='post')
    prediction = model.predict(padded, verbose=0)[0][0]
    return 'Positive' if prediction >= 0.5 else 'Negative'
sentences = [
    'This movie was amazing and I really enjoyed it',
    'This was a terrible movie and a waste of time',
    'The acting was excellent and the story was beautiful',
    'I hated this movie it was boring and disappointing'
]
for text in sentences:
    print('\nReview:', text)
    for name, model in models.items():
        print(name, ':', predict_sentiment(text, model))
 
# 10. Try your own review
text = "I really enjoyed this movie"
for name, model in models.items():
    print(name, ':', predict_sentiment(text, model))