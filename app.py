from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import pickle
import numpy as np
import json, os
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# LOAD DATA
# =========================

df = pd.read_csv("recipes_indexed.csv")

with open("tfidf_model.pkl", "rb") as f:
    tfidf = pickle.load(f)

ingredient_matrix = tfidf.transform(df["Ingredients"].fillna(""))

FEEDBACK_FILE = "recipe_feedback.json"

if not os.path.exists(FEEDBACK_FILE):
    with open(FEEDBACK_FILE, "w") as f:
        json.dump([], f)

# =========================
# ADVANCED MODULES
# =========================

def calculate_bmi(weight, height):
    try:
        height_m = height / 100
        bmi = weight / (height_m ** 2)
        return round(bmi, 2)
    except:
        return None


def get_bmi_category(bmi):
    if bmi is None:
        return "Unknown"
    if bmi < 18.5:
        return "Underweight"
    elif bmi < 24.9:
        return "Normal"
    elif bmi < 29.9:
        return "Overweight"
    else:
        return "Obese"


def goal_nutrient_weight(goal, calories, protein):
    if goal == "weight_loss":
        return (-0.004 * calories) + (0.015 * protein)
    elif goal == "muscle_gain":
        return (0.02 * protein) - (0.001 * calories)
    return 0


def health_risk_adjustment(bp, sugar, cholesterol, calories, fat, ingredients_text):
    adjustment = 0

    # Stronger dynamic penalty
    if bp == "high" and fat > 20:
        adjustment -= 0.15

    if sugar == "high":
        if calories > 350:
            adjustment -= 0.20
        if "sugar" in ingredients_text:
            adjustment -= 0.25

    if cholesterol == "high" and fat > 25:
        adjustment -= 0.15

    return adjustment


# =========================
# SUBSTITUTION DICTIONARY
# =========================

substitution_dict = {

    # Dairy Alternatives
    "milk": ["almond milk", "soy milk", "oat milk"],
    "butter": ["olive oil", "coconut oil"],
    "ghee": ["olive oil", "avocado oil"],
    "cream": ["greek yogurt", "low fat yogurt"],
    "cheese": ["cottage cheese", "tofu"],
    "paneer": ["tofu", "ricotta"],
    "curd": ["greek yogurt", "plant based yogurt"],
    "condensed milk": ["coconut milk", "evaporated milk"],
    "whipping cream": ["hung curd", "cashew cream"],
    "ice cream": ["frozen yogurt", "banana ice cream"],

    # Sugar Alternatives
    "sugar": ["stevia", "honey", "jaggery"],
    "white sugar": ["coconut sugar", "date syrup"],
    "brown sugar": ["jaggery powder", "maple syrup"],
    "powdered sugar": ["stevia powder"],
    "corn syrup": ["honey", "maple syrup"],
    "chocolate": ["dark chocolate 70%", "cocoa nibs"],
    "sweet syrup": ["agave nectar", "maple syrup"],

    # Flour Alternatives
    "maida": ["whole wheat flour", "oat flour"],
    "all purpose flour": ["oat flour", "almond flour"],
    "wheat flour": ["ragi flour", "multigrain flour"],
    "rice flour": ["corn flour", "arrowroot powder"],
    "corn flour": ["arrowroot powder", "tapioca flour"],
    "besan": ["oat flour", "chickpea flour"],
    "bread crumbs": ["oats powder", "crushed cornflakes"],

    # Rice & Grain Alternatives
    "white rice": ["brown rice", "quinoa"],
    "basmati rice": ["millet", "brown rice"],
    "rice": ["millet", "quinoa"],
    "fried rice": ["cauliflower rice"],
    "noodles": ["whole wheat noodles", "zucchini noodles"],
    "pasta": ["zucchini noodles", "whole wheat pasta"],
    "semolina": ["oats powder", "ragi flour"],

    # Oil Alternatives
    "vegetable oil": ["olive oil", "avocado oil"],
    "sunflower oil": ["coconut oil", "groundnut oil"],
    "refined oil": ["cold pressed oil"],
    "palm oil": ["olive oil"],
    "oil": ["olive oil", "coconut oil"],

    # Protein Alternatives
    "chicken": ["tofu", "soy chunks"],
    "mutton": ["mushroom", "soy chunks"],
    "beef": ["soy chunks", "lentils"],
    "fish": ["paneer", "tofu"],
    "prawns": ["mushroom"],
    "egg": ["flaxseed mixture", "chia seed gel"],
    "soya chunks": ["lentils"],
    "dal": ["chickpeas", "rajma"],
    "paneer cubes": ["tofu cubes"],

    # Vegetable Substitutes
    "potato": ["sweet potato", "cauliflower"],
    "onion": ["spring onion", "leeks"],
    "garlic": ["garlic powder"],
    "tomato": ["tomato puree", "red bell pepper"],
    "capsicum": ["bell pepper"],
    "spinach": ["kale", "lettuce"],
    "cabbage": ["lettuce"],
    "carrot": ["zucchini"],
    "beans": ["peas"],
    "brinjal": ["zucchini"],
    "cauliflower": ["broccoli"],
    "peas": ["edamame"],
    "mushroom": ["tofu cubes"],

    # Carb & Bakery Alternatives
    "white bread": ["multigrain bread", "whole wheat bread"],
    "burger bun": ["whole wheat bun"],
    "pizza base": ["multigrain base", "cauliflower base"],
    "wrap": ["multigrain roti"],
    "paratha": ["chapati"],

    # Sauce & Flavor
    "mayonnaise": ["hung curd", "greek yogurt"],
    "soy sauce": ["tamari", "coconut aminos"],
    "vinegar": ["lemon juice", "apple cider vinegar"],
    "salt": ["rock salt", "pink salt"],
    "baking powder": ["baking soda + lemon juice"],
    "custard powder": ["corn starch"],
    "jam": ["fruit puree"],
    "butterscotch": ["caramel"],
    "vanilla essence": ["almond essence"],

    # Nuts & Seeds
    "peanut": ["almond", "sunflower seeds"],
    "cashew": ["walnut", "almond"],
    "almond": ["pumpkin seeds", "sunflower seeds"],
    "walnut": ["almond"],
    "raisins": ["dates"],

    # Beverages
    "soda": ["sparkling water"],
    "cola": ["lemon soda"],
    "energy drink": ["coconut water"]
}

def get_substitutions(user_ingredients):
    suggestions = {}
    for ing in user_ingredients:
        if ing in substitution_dict:
            suggestions[ing] = substitution_dict[ing]
    return suggestions


def generate_explanation(goal, ingredient_score, health_adjustment, sugar):
    explanation = []

    if ingredient_score > 0.6:
        explanation.append("Strong ingredient match")

    if goal == "weight_loss":
        explanation.append("Optimized for weight loss")

    if goal == "muscle_gain":
        explanation.append("High protein support")

    if sugar == "high":
        explanation.append("Sugar controlled adjustment applied")

    if health_adjustment < 0:
        explanation.append("Adjusted for health conditions")

    return ", ".join(explanation)


# =========================
# REQUEST MODELS
# =========================

class RequestData(BaseModel):
    ingredients: list[str]
    goal: str
    bp: str
    sugar: str
    cholesterol: str
    allergies: str
    max_time: int
    food_type: str
    top_k: int = 5
    weight: float | None = None
    height: float | None = None


class FeedbackData(BaseModel):
    dish: str
    type: str
    message: str = ""


# =========================
# SAVE FEEDBACK
# =========================

@app.post("/feedback")
def save_feedback(data: FeedbackData):

    with open(FEEDBACK_FILE, "r") as f:
        items = json.load(f)

    items.append({
        "dish": data.dish,
        "type": data.type,
        "message": data.message
    })

    with open(FEEDBACK_FILE, "w") as f:
        json.dump(items, f)

    return {"message": "feedback saved"}


# =========================
# RECOMMEND FUNCTION
# =========================

@app.post("/recommend")
def recommend(data: RequestData):

    user_ingredients = [i.strip().lower() for i in data.ingredients if i.strip()]
    allergy_items = [a.strip().lower() for a in data.allergies.split(",") if a.strip()]

    bmi = None
    bmi_category = None

    if data.weight and data.height:
        bmi = calculate_bmi(data.weight, data.height)
        bmi_category = get_bmi_category(bmi)

    text = " ".join(user_ingredients)
    user_vec = tfidf.transform([text])
    cosine_scores = cosine_similarity(user_vec, ingredient_matrix).flatten()

    with open(FEEDBACK_FILE, "r") as f:
        feedback_data = json.load(f)

    liked_recipes = [f["dish"] for f in feedback_data if f["type"] == "like"]
    disliked_recipes = [f["dish"] for f in feedback_data if f["type"] == "dislike"]

    results = []

    for i in range(len(df)):

        row = df.loc[i]
        dish_name = row["Dish"]

        recipe_ingredients_text = str(row["Ingredients"]).lower()

        recipe_ingredients = [
            x.strip().lower()
            for x in recipe_ingredients_text.split(",")
        ]

        if data.food_type.lower() != "all":
            if data.food_type.lower() not in str(row["Diet"]).lower():
                continue

        prep_time = str(row["Prep_Time"])
        try:
            time_number = int("".join(filter(str.isdigit, prep_time)))
            if time_number > data.max_time:
                continue
        except:
            pass

        matched_count = 0
        for ing in user_ingredients:
            if any(ing in recipe_ing for recipe_ing in recipe_ingredients):
                matched_count += 1

        ingredient_score = matched_count / len(user_ingredients) if user_ingredients else 0
        cosine_score = cosine_scores[i]

        final_score = (0.6 * ingredient_score) + (0.4 * cosine_score)

        if any(a in recipe_ingredients_text for a in allergy_items):
            final_score = 0

        if dish_name in liked_recipes:
            final_score += 0.15

        if dish_name in disliked_recipes:
            final_score -= 0.15

        nutrient_adjustment = goal_nutrient_weight(
            data.goal,
            float(row["Calories"]),
            float(row["Protein_g"])
        )

        health_adjustment = health_risk_adjustment(
            data.bp,
            data.sugar,
            data.cholesterol,
            float(row["Calories"]),
            float(row["Fat_g"]),
            recipe_ingredients_text
        )

        final_score += nutrient_adjustment
        final_score += health_adjustment

        match_percent = round(max(min(final_score, 1), 0) * 100, 2)

        explanation = generate_explanation(
            data.goal,
            ingredient_score,
            health_adjustment,
            data.sugar
        )

        results.append({
            "dish": dish_name,
            "cuisine": row["Cuisine"],
            "diet": row["Diet"],
            "prep_time": row["Prep_Time"],
            "calories": float(row["Calories"]),
            "protein": float(row["Protein_g"]),
            "carbs": float(row["Carbs_g"]),
            "fat": float(row["Fat_g"]),
            "procedure": str(row["Instructions"]),
            "match_percent": match_percent,
            "disliked_before": dish_name in disliked_recipes,
            "explanation": explanation,
            "substitutions": get_substitutions(user_ingredients)
            

            

        })

    results = sorted(results, key=lambda x: x["match_percent"], reverse=True)

    return {
        "bmi": bmi,
        "bmi_category": bmi_category,
        "recommendations": results[:data.top_k]
    }