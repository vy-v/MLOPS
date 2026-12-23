"""Bidirectional LSTM of Main_DL.py, without its two test-set leaks."""
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split


def train_lstm(cfg, out_dir):
    import tensorflow as tf
    from tensorflow.keras import callbacks, layers, models
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.utils import pad_sequences

    m = cfg.model
    tf.keras.utils.set_random_seed(cfg.seed)
    tf.config.experimental.enable_op_determinism()

    base = f"{cfg.data.prepared_dir}/dl"
    train = pd.read_csv(f"{base}/train.csv", keep_default_na=False)
    test = pd.read_csv(f"{base}/test.csv", keep_default_na=False)
    labels = list(cfg.data.labels)
    fit, val = train_test_split(train, test_size=m.val_size, random_state=cfg.seed,
                                stratify=train["label"])

    tokenizer = Tokenizer(num_words=m.vocabulary_size)
    tokenizer.fit_on_texts(fit["text"])

    def encode(part):
        x = pad_sequences(tokenizer.texts_to_sequences(part["text"]), maxlen=m.max_text_len)
        y = tf.keras.utils.to_categorical([labels.index(v) for v in part["label"]], len(labels))
        return x, y

    x_fit, y_fit = encode(fit)
    x_val, y_val = encode(val)
    x_test, _ = encode(test)

    model = models.Sequential([
        layers.Input(shape=(m.max_text_len,)),
        layers.Embedding(m.vocabulary_size, m.emb_dim),
        layers.SpatialDropout1D(m.spatial_dropout),
        layers.Bidirectional(layers.LSTM(m.lstm_units, dropout=m.lstm_dropout,
                                         recurrent_dropout=m.recurrent_dropout)),
        layers.Dropout(m.dropout),
        layers.Dense(m.dense_units, activation="relu"),
        layers.Dropout(m.dropout),
        layers.Dense(len(labels), activation="softmax"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(m.learning_rate),
                  loss="categorical_crossentropy", metrics=["acc"])
    history = model.fit(
        x_fit, y_fit, validation_data=(x_val, y_val), epochs=m.epochs, batch_size=m.batch_size,
        callbacks=[
            callbacks.EarlyStopping(monitor="val_acc", mode="max", restore_best_weights=True,
                                    patience=m.early_stopping_patience),
            callbacks.ReduceLROnPlateau(monitor="val_loss", factor=m.lr_factor,
                                        patience=m.lr_patience),
        ])

    model.save(out_dir / "model.keras")
    joblib.dump(tokenizer, out_dir / "tokenizer.joblib")
    y_pred = [labels[i] for i in model.predict(x_test).argmax(axis=1)]
    return test, y_pred, history.history
