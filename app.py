from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

print("Loading model...")
model=joblib.load('house_price_model.pkl')


# new_hou_data={
#     'Gr Liv Area': [2000],
#     'Year Built': [2009],
#     'Overall Qual': [7]
# }
# new_data=pd.DataFrame(new_hou_data)

# pred_price=L_model.predict(new_data)
# print(f'Predicted Price: ${pred_price[0]:,.2f}')

# 2. Define the main webpage route
@app.route('/', methods=['GET', 'POST'])
def home():
    predicted_price = None  # Default state before the user clicks submit

    # If the user clicked the "Predict" button on the website...
    if request.method == 'POST':
        # Grab the numbers they typed into the HTML form
        data = {
            'Gr Liv Area': [float(request.form['area'])],
            'Year Built': [int(request.form['year'])],
            'Overall Qual': [int(request.form['quality'])],
            'Total_Baths': [float(request.form['baths'])],
            'Total Bsmt SF': [float(request.form['bsmt'])],
            'Garage Cars': [int(request.form['garage'])],
            'Neighborhood': [request.form['neighborhood']],
            'Exter Qual': [request.form['exter_qual']],
            'Kitchen Qual': [request.form['kitchen_qual']]
        }
        

        # Format it exactly how the model expects it
        user_data = pd.DataFrame(data)

        # Ask the model for the answer
        raw_prediction = model.predict(user_data)[0]
        
        # Format the number to look like currency (e.g., $250,000.00)
        predicted_price = f"${raw_prediction:,.2f}"

    # Send the user back to the HTML page, passing the prediction if we have one
    return render_template('index.html', prediction=predicted_price)

if __name__ == '__main__':
    # Start the server!
    app.run(debug=True)