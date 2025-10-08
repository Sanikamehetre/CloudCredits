from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load dataset and model
data = pd.read_csv('final_dataset.csv')
with open("RidgeModel.pkl", 'rb') as f:
    pipe = pickle.load(f)  # Must be full sklearn Pipeline

@app.route('/')
def index():
    bedrooms = sorted(data['beds'].unique())
    bathrooms = sorted(data['baths'].unique())
    sizes = sorted(data['size'].unique())
    zip_codes = sorted(data['zip_code'].unique())

    return render_template('index.html', bedrooms=bedrooms, bathrooms=bathrooms, sizes=sizes, zip_codes=zip_codes)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Fetch input from form
        bedrooms = int(request.form.get('beds'))
        bathrooms = float(request.form.get('baths'))
        size = float(request.form.get('size'))
        zipcode = int(request.form.get('zip_code'))

        # Format input for model
        input_data = pd.DataFrame([[bedrooms, bathrooms, size, zipcode]],
                                  columns=['beds', 'baths', 'size', 'zip_code'])

        # Predict
        prediction = pipe.predict(input_data)[0]

        return render_template('index.html',
                               bedrooms=sorted(data['beds'].unique()),
                               bathrooms=sorted(data['baths'].unique()),
                               sizes=sorted(data['size'].unique()),
                               zip_codes=sorted(data['zip_code'].unique()),
                               prediction_text=f"Predicted House Price: ₹ {round(prediction, 2):,}")

    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == "__main__":
    app.run(debug=True, port=5000)
