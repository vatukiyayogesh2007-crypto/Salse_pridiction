import streamlit as st 
import pandas as pd 
import joblib 


model = joblib.load("model.pkl")
pipeline = joblib.load("pipeline.pkl")

st.set_page_config(page_title="Salse_discount_Pridiciton")

st.title("Salse_Pridiction")
st.write("Enter Below Details :- ")


name = st.text_input("Enter your name :-  ",value= "Aqualogica Glow+ Dewy Sunscreen SPF 50 PA+++ ")
main_category = st.text_input("Enter Main Category  :-  ",value="stores")
sub_category = st.text_input("Enter sub category :-  ",value="Amazon Fashion")
image = st.text_area("Enter image  url",value="https://m.media-amazon.com/images/I/51TSC6Uogx")
link = st.text_area("Enter link ",value="https://www.amazon.in/Aqualogica-Sunscreen")
ratings = st.number_input("Enter  Ratings :- ",value=4)
no_of_ratings = st.number_input("Enter no_of_Ratings :- ",value= 269)
discount_price = st.number_input("Enter Discount Price :- ",value=351)
actual_price = st.number_input("Enter Actual Price  :- ",value= 399)
ratings_cat = st.number_input("Enter Rating Cat :- ",value=3)


if st.button("Prediction"):
    input_data = pd.DataFrame([{
        "name" : name
        "main_category" : main_category
        "sub_category" : sub_category
        "image" :  image 
        "link" :  link
        "ratings" : ratings
        "no_of_ratings" : no_of_ratings
        "discount_price" :  discount_price
        "actual_price" :  actual_price
        "ratings_cat" :  ratings_cat
    }])

    train_data = pipeline.transform(input_data)
    prediction = model.predict(train_data)

    st.success(f"Prediction discount :- {prediction[0]}")