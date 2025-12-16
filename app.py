from flask import Flask, flash, render_template, request, redirect, url_for
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)
app.secret_key = "your_super_secret_key_1234"
# =======================================================
# 🧠 LOAD TRAINED MODEL + SCALER + FEATURE COLUMNS
# =======================================================
model = pickle.load(open('lr_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))
feature_columns = pickle.load(open('feature_cols.pkl', 'rb'))

categorical_cols = ['category', 'gender', 'state']
numerical_cols = ['cc_num','amt', 'city_pop', 'trans_hour', 'trans_day_of_week', 'time_diff', 'distance_km']

# =======================================================
# 🌐 ROUTES
# =======================================================

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

# ===== Contact Page =====
@app.route('/contact', methods=['GET', 'POST'])
def contact():
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        subject = request.form.get('subject')
        message = request.form.get('message')

        # You can save this to DB or send email here
        print(f"Message from {name} ({email}): {subject} - {message}")

        flash("Your message has been sent successfully!", "success")
        return redirect(url_for('contact'))

    return render_template('contact.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect form data
        form_data = request.form

        # 1️⃣ Extract user inputs
        input_data = {
            'cc_num':int(form_data['cc_num']),
            'amt': float(form_data['amt']),
            'city_pop': float(form_data['city_pop']),
            'trans_hour': int(form_data['trans_hour']),
            'trans_day_of_week': int(form_data['trans_day_of_week']),
            'time_diff': float(form_data['time_diff']),
            'distance_km': float(form_data['distance_km']),
            'category': form_data['category'],
            'gender': form_data['gender'],
            'state': form_data['state']
        }

        # 2️⃣ Convert to DataFrame
        df_input = pd.DataFrame([input_data])

        # 3️⃣ Scale numerical features FIRST (before one-hot encoding)
        scaled_values = scaler.transform(df_input[numerical_cols])
        for i, col in enumerate(numerical_cols):
            df_input[col] = scaled_values[:, i]

        # 4️⃣ One-hot encode categorical variables
        df_encoded = pd.get_dummies(df_input, columns=categorical_cols, drop_first=True)

        # 5️⃣ Reindex to match training columns
        df_encoded = df_encoded.reindex(columns=feature_columns, fill_value=0)

        # 6️⃣ Predict using model
        prediction = model.predict(df_encoded)[0]
        confidence = None
        if hasattr(model, "predict_proba"):
            confidence = model.predict_proba(df_encoded)[0][int(prediction)]

        # 7️⃣ Prepare result
        result_text = "🚨 FRAUDULENT TRANSACTION 🚨" if prediction == 1 else "✅ SAFE TRANSACTION ✅"

        return render_template(
            'result.html',
            result=result_text,
            confidence=confidence,
            data=input_data
        )

    except Exception as e:
        return render_template('result.html', result=f"⚠️ Error: {str(e)}", data={})


# =======================================================
# 🚀 RUN SERVER
# =======================================================
if __name__ == '__main__':
    app.run(debug=True)
