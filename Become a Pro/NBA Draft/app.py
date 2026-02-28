import streamlit as st
import pandas as pd
import joblib

# Modeli yükle
model = joblib.load("NBADraft.pkl")

st.title("🏀 NBA Draft Tahmin Uygulaması")

st.write("Oyuncu istatistiklerini gir ve tahmini sonucu gör.")

# Input alanları
year = st.number_input("Year", value=2000)
rank = st.number_input("Rank", value=1)
overall_pick = st.number_input("Overall Pick", value=1)
years_active = st.number_input("Years Active", value=1)
games = st.number_input("Games", value=1)
minutes_played = st.number_input("Minutes Played", value=1.0)
points = st.number_input("Points", value=1.0)
total_rebounds = st.number_input("Total Rebounds", value=1.0)
assists = st.number_input("Assists", value=1.0)
field_goal_percentage = st.number_input("Field Goal %", value=0.0)
three_point_percentage = st.number_input("3 Point %", value=0.0)
free_throw_percentage = st.number_input("Free Throw %", value=0.0)
average_minutes_played = st.number_input("Average Minutes", value=0.0)
points_per_game = st.number_input("Points Per Game", value=0.0)
average_total_rebounds = st.number_input("Avg Total Rebounds", value=0.0)
average_assists = st.number_input("Avg Assists", value=0.0)
win_shares = st.number_input("Win Shares", value=0.0)
win_shares_per_48_minutes = st.number_input("Win Shares per 48", value=0.0)
box_plus_minus = st.number_input("Box Plus Minus", value=0.0)
value_over_replacement = st.number_input("Value Over Replacement", value=0.0)

if st.button("Tahmin Et"):

    input_data = pd.DataFrame([[
        year, rank, overall_pick, years_active, games,
        minutes_played, points, total_rebounds, assists,
        field_goal_percentage, three_point_percentage,
        free_throw_percentage, average_minutes_played,
        points_per_game, average_total_rebounds,
        average_assists, win_shares,
        win_shares_per_48_minutes,
        box_plus_minus
    ]], columns=[
        'year', 'rank', 'overall_pick', 'years_active', 'games',
        'minutes_played', 'points', 'total_rebounds', 'assists',
        'field_goal_percentage', '3_point_percentage',
        'free_throw_percentage', 'average_minutes_played',
        'points_per_game', 'average_total_rebounds',
        'average_assists', 'win_shares',
        'win_shares_per_48_minutes',
        'box_plus_minus'
    ])

    prediction = model.predict(input_data)

    st.success(f"Tahmin Sonucu: {prediction[0]}")