# Pokémon Legendary Prediction Web Application       

This project is a machine learning–powered web application that predicts whether a Pokémon is Legendary or Not Legendary based on its attributes. The application integrates a trained Random Forest classification model with a Flask-based web interface to provide real-time predictions and model insights.

## Overview               
      
The Pokémon Legendary Prediction Web Application allows users to input Pokémon characteristics such as base stats, generation, types, physical attributes, and special properties. Based on these inputs, the system predicts the Legendary status and provides the probability associated with the prediction. 
  
The project demonstrates the complete machine learning lifecycle, including feature engineering, model training, and deployment as a web application.
   
## Features       
       
- Predicts Legendary or Not Legendary Pokémon     
- Displays probability score for Legendary classification         
- Supports multiple Pokémon attributes including base stats and types       
- Interactive dashboard showing feature importance  
- Clean, responsive, and user-friendly interface  
- Real-time prediction using a trained machine learning model  
- Security headers on every response (nosniff, no framing, CSP, no-referrer, device APIs off)  

## Technology Stack 

- Python
- Flask
- Scikit-learn
- NumPy
- Bootstrap
- Chart.js

## Machine Learning Model

The prediction model is a Random Forest Classifier trained on Pokémon dataset features, including:

- Base stats (HP, Attack, Defense, Special Attack, Special Defense, Speed)
- Pokémon generation
- Pokémon types (one-hot encoded)
- Pokémon color
- Physical attributes (height and weight)
- Catch rate
- Special properties such as Mega Evolution and Gender availability

The model outputs both the predicted class and the probability of a Pokémon being Legendary.

## Project Structure

```

Pok-mon-Legendary-Prediction-Web-Application/
│── app.py
│── pokemon_model.pickle
│── requirements.txt
│── Pokemon.ipynb
│
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── result.html
│   ├── dashboard.html
│   ├── model_error.html
│   └── error.html
│
├── tests/
│   ├── test_feature_vector.py
│   └── test_app_routes.py
└── static/
    ├── css/
    │   └── style.css
    └── js/
        └── app.js

```

## Installation and Setup

1. Clone the repository:
```

git clone https://github.com/NoorullahZamindar-007/Pok-mon-Legendary-Prediction-Web-Application.git

```

2. Navigate to the project directory:
```

cd Pok-mon-Legendary-Prediction-Web-Application

```

3. Install required dependencies:
```

pip install -r requirements.txt

```

4. Run the Flask application:
```

python app.py

```

5. Open your browser and visit:
```

[http://127.0.0.1:5000/](http://127.0.0.1:5000/)

```

## Configuration

| Variable      | Default       | Purpose                                                              |
|---------------|---------------|----------------------------------------------------------------------|
| `SECRET_KEY`  | dev key       | Flask session signing key (set a real one in production)             |
| `PORT`        | `5000`        | Port the app listens on (invalid or out-of-range values fall back to 5000) |
| `FLASK_HOST`  | `127.0.0.1`   | Host interface to bind                                               |
| `FLASK_DEBUG` | `0`           | Set to `1` to enable Flask debug mode locally                        |

The model loads lazily on first use: if `pokemon_model.pickle` is missing
or corrupt, the app still starts and shows a friendly error page instead
of crashing.

## Health check

`GET /health` returns `{"status": "ok", "model": "loaded"}` (or
`"unavailable"` when the pickle is missing) — a liveness probe for
container and PaaS hosts. It always answers 200 while the app is up.

## Running tests

```bash
pip install -r requirements.txt
pip install pytest
python -m pytest tests/
```

The tests import `app.py`, which needs NumPy (and the pinned
scikit-learn for the model pickle), so installing only pytest is not
enough — a fresh environment with just pytest fails at collection
with `ModuleNotFoundError: No module named 'numpy'`. The suite covers form parsing and feature-vector building (clamping of
out-of-range inputs, string-label handling, probability helpers) and the
dashboard's feature-importance handling. The route tests cover the
branded error pages (404/405/413/500), the 16 KB form-size cap —
including chunked uploads, which Werkzeug would otherwise silently
truncate to the cap instead of rejecting — the
`/health` liveness probe, and rendering `/dashboard` with a stub model. It also runs directly without
pytest:

```bash
python tests/test_feature_vector.py
```

## Usage

- Enter Pokémon attributes in the input form
- Select Pokémon type(s) and color
- Submit the form to get the Legendary prediction
- View prediction probability and input summary
- Access the dashboard to analyze feature importance

## Use Case

This project demonstrates how machine learning models can be deployed into production-like environments using Flask. It is suitable for learning purposes, portfolio presentation, and as a reference for deploying classification models as web applications.

## Author

Noorullah Zamindar  
Machine Learning and AI Engineer
```

---

