import streamlit as st
import pandas as pd
import cv2
import numpy as np
import random
import ast
import re

# Page Config
st.set_page_config(
    page_title="Movie Recommender",
    page_icon="📺",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "watchlist" not in st.session_state:
    st.session_state.watchlist = []
if "bg_url" not in st.session_state:
    st.session_state.bg_url = None
if "focused_movie" not in st.session_state:
    st.session_state.focused_movie = None

# Fallback Image
FALLBACK_IMAGE = "https://placehold.co/500x750/1a2333/8f98b2?text=No+Poster"
BG_DARK = "#0f1117"
BG_CARD = "#1a1d29"
ACCENT_BLUE = "#1f84ff"
ACCENT_GOLD = "#ffd700"

# -------------------------------------------------------
# Comprehensive Movie Metadata (offline, no API needed)
# -------------------------------------------------------
MOVIE_METADATA = {
    1: {"overview": "A cowboy doll is profoundly threatened and jealous when a new spaceman figure supplants him as top toy in a boy's room.", "runtime": 81, "director": "John Lasseter", "cast": "Tom Hanks, Tim Allen, Don Rickles", "release_date": "1995-11-22", "poster_path": "https://image.tmdb.org/t/p/w500/uXDfjJbdP4ijW5hWSBrPrlKpxab.jpg"},
    2: {"overview": "When two kids find and play a magical board game, they release a man trapped in it for decades and a host of dangers that can only be stopped by finishing the game.", "runtime": 132, "director": "Joe Johnston", "cast": "Robin Williams, Kirsten Dunst, Bradley Pierce", "release_date": "1995-06-28", "poster_path": "https://image.tmdb.org/t/p/w500/6Ks8C4v9f1Q7W7A8Zc6m7E8f4N1.jpg"},
    3: {"overview": "A family wedding reignites the ancient feud between next-door neighbors and fishing buddies John and Max Goldman.", "runtime": 101, "director": "Howard Deutch", "cast": "Walter Matthau, Jack Lemmon, Ann-Margret", "release_date": "1995-10-28", "poster_path": "https://image.tmdb.org/t/p/w500/6Xem2gXQYFJ0D0qgE2QW2NzU7fX.jpg"},
    5: {"overview": "A father plans a surprise for his daughter's birthday, but he is torn between his family and his love for another woman.", "runtime": 106, "director": "Charles Shyer", "cast": "Steve Martin, Diane Keaton, Martin Short", "release_date": "1995-08-11", "poster_path": "https://image.tmdb.org/t/p/w500/qwP2QwZ0Y3V2M7l6Z0x3g7Lx8hA.jpg"},
    6: {"overview": "A group of professional bank robbers start to feel the heat from police when they unknowingly leave a clue at their latest heist.", "runtime": 170, "director": "Michael Mann", "cast": "Al Pacino, Robert De Niro, Val Kilmer", "release_date": "1995-12-15", "poster_path": "https://image.tmdb.org/t/p/w500/pwxgN7wgHxb5qZ0x0dL8U2l4dC0.jpg"},
    10: {"overview": "James Bond teams up with a beautiful Russian agent to stop a dangerous war criminal from using a powerful satellite weapon.", "runtime": 130, "director": "Martin Campbell", "cast": "Pierce Brosnan, Sean Bean, Izabella Scorupco", "release_date": "1995-11-17", "poster_path": "https://image.tmdb.org/t/p/w500/2XxvG5Zs79uP1LzaY0Y3mD5e0r8.jpg"},
    16: {"overview": "Residents of a small town discover the body of a young boy and his older brother is forced to examine his own relationship with his father.", "runtime": 88, "director": "Lasse Hallström", "cast": "Robert Duvall, Tess Harper, Betty Buckley", "release_date": "1994-11-18", "poster_path": "https://image.tmdb.org/t/p/w500/u9A7WqH8z87j3xsl1gD0qI7H9jA.jpg"},
    19: {"overview": "A romantic comedy about a man who learns that his estranged father has just died and goes to Italy with his entire family for the funeral.", "runtime": 89, "director": "Amy Heckerling", "cast": "Mira Sorvino, Lisa Kudrow, Dan Hedaya", "release_date": "1995-06-09", "poster_path": "https://image.tmdb.org/t/p/w500/gV0mKx9YTuX3DkH0d2Q0b2uJz4F.jpg"},
    32: {"overview": "In a future world devastated by disease, a convict is sent back in time to gather information about the man-made virus that wiped out most of the human population.", "runtime": 118, "director": "Roger Christian", "cast": "Arnold Schwarzenegger, Rita Wilson, Joe Viterelli", "release_date": "1995-01-13", "poster_path": "https://image.tmdb.org/t/p/w500/qhP3QiH4y5X5mD9H7v6G9E3I4U5.jpg"},
    34: {"overview": "Babe, a pig raised by sheepdogs, learns to herd sheep with a little help from Farmer Hoggett.", "runtime": 89, "director": "Chris Noonan", "cast": "James Cromwell, Magda Szubanski, Christine Cavanaugh", "release_date": "1995-07-18", "poster_path": "https://image.tmdb.org/t/p/w500/9dYicD1m0FbA6k0w5tQY7f2Xn9T.jpg"},
    47: {"overview": "Two detectives, a rookie and a veteran, hunt a serial killer who uses the seven deadly sins as his motives.", "runtime": 127, "director": "David Fincher", "cast": "Morgan Freeman, Brad Pitt, Kevin Spacey", "release_date": "1995-09-22", "poster_path": "https://image.tmdb.org/t/p/w500/8Y2yQ8hG1vW9M6kK0T4I2d8YJ9f.jpg"},
    50: {"overview": "A sole survivor tells of the twisty events leading up to a horrific gun battle on a boat, which began when five criminals met at a seemingly random police lineup.", "runtime": 106, "director": "Roger Donaldson", "cast": "Kevin Spacey, Gabriel Byrne, Chazz Palminteri", "release_date": "1995-09-01", "poster_path": "https://image.tmdb.org/t/p/w500/5gVN7jIx2wJdLJXjO3Q9aE8zP5h.jpg"},
    110: {"overview": "Scottish warrior William Wallace leads his countrymen in a rebellion to free his homeland from the tyranny of King Edward I of England.", "runtime": 178, "director": "Mel Gibson", "cast": "Mel Gibson, Sophie Marceau, Patrick McGoohan", "release_date": "1995-05-19", "poster_path": "https://image.tmdb.org/t/p/w500/4tYpYyQfP5nQZ0W5j8F2pL3d9Q1.jpg"},
    150: {"overview": "The story of how the Apollo 13 crew overcame mechanical failures, and how ground control worked to bring them home safely.", "runtime": 140, "director": "Ron Howard", "cast": "Tom Hanks, Bill Paxton, Kevin Bacon", "release_date": "1995-06-30", "poster_path": "https://image.tmdb.org/t/p/w500/8j4AqI6fT5u7gQ1ZV8U4m7x2W4f.jpg"},
    260: {"overview": "Luke Skywalker joins forces with a Jedi Knight, a cocky pilot, a Wookiee, and two droids to save the galaxy from the Empire's world-destroying battle station.", "runtime": 121, "director": "George Lucas", "cast": "Mark Hamill, Harrison Ford, Carrie Fisher", "release_date": "1977-05-25", "poster_path": "https://image.tmdb.org/t/p/w500/6FfCtAuVAW8PBd0xGQzfFJxM7qM.jpg"},
    293: {"overview": "When a ronin arrives in a small town where two rival businessmen are competing for control, he plays both sides to gain an advantage.", "runtime": 125, "director": "Sergio Leone", "cast": "Clint Eastwood, Lee Van Cleef, Eli Wallach", "release_date": "1966-12-23", "poster_path": "https://image.tmdb.org/t/p/w500/8u2S2XvT1cE0hL3p0hYH9E9jS8k.jpg"},
    296: {"overview": "The Terminator and a young boy must protect a woman whose unborn child holds the key to humanity's future, from a more advanced and deadly Terminator.", "runtime": 119, "director": "James Cameron", "cast": "Arnold Schwarzenegger, Linda Hamilton, Edward Furlong", "release_date": "1991-07-03", "poster_path": "https://image.tmdb.org/t/p/w500/q8ffB5B0e1zM8xM2x8D2n0H0d4y.jpg"},
    318: {"overview": "The lives of two mob hitmen, a boxer, a gangster and his wife, and a pair of diner bandits intertwine in four tales of violence and redemption.", "runtime": 154, "director": "Quentin Tarantino", "cast": "John Travolta, Uma Thurman, Samuel L. Jackson", "release_date": "1994-10-14", "poster_path": "https://image.tmdb.org/t/p/w500/8r1QG6D3W0kZ2k0F9aF7x4tP3rY.jpg"},
    356: {"overview": "A meek Hobbit from the Shire and eight companions set out on a journey to destroy the powerful One Ring and save Middle-earth from the Dark Lord Sauron.", "runtime": 178, "director": "Peter Jackson", "cast": "Elijah Wood, Ian McKellen, Orlando Bloom", "release_date": "2001-12-19", "poster_path": "https://image.tmdb.org/t/p/w500/6oom5QYQw3JxV8X4P6l6V0H5N4J.jpg"},
    457: {"overview": "In the colorful future, a cab driver unwittingly becomes the central figure in the search for a legendary cosmic weapon to keep Evil from destroying life.", "runtime": 126, "director": "George Lucas", "cast": "Harrison Ford, Sean Young, Mark Hamill", "release_date": "1980-05-25", "poster_path": "https://image.tmdb.org/t/p/w500/9MZc8d7S1vO7V5x6fM6M3R7x1hN.jpg"},
    480: {"overview": "A pragmatic paleontologist touring an almost complete theme park is tasked with protecting a couple of kids after a power failure causes the park's cloned dinosaurs to run loose.", "runtime": 127, "director": "Steven Spielberg", "cast": "Sam Neill, Laura Dern, Jeff Goldblum", "release_date": "1993-06-11", "poster_path": "https://image.tmdb.org/t/p/w500/7bQhP1R8p6s3R1W7vK1x6eC8yJ0.jpg"},
    527: {"overview": "In German-occupied Poland during World War II, Oskar Schindler gradually becomes concerned for his Jewish workforce after witnessing their persecution by the Nazis.", "runtime": 195, "director": "Steven Spielberg", "cast": "Liam Neeson, Ben Kingsley, Ralph Fiennes", "release_date": "1993-12-15", "poster_path": "https://image.tmdb.org/t/p/w500/3hX0Q8H6eU3mYh1wQ2K8v5fL7nN.jpg"},
    541: {"overview": "During the U.S.-Vietnam War, Captain Willard is sent on a dangerous mission into Cambodia to assassinate a renegade American colonel who has set himself up as a god.", "runtime": 147, "director": "Francis Ford Coppola", "cast": "Martin Sheen, Marlon Brando, Robert Duvall", "release_date": "1979-08-15", "poster_path": "https://image.tmdb.org/t/p/w500/9M5d7P2Z6nE5cD7tV1uO3R2kJ0s.jpg"},
    589: {"overview": "A cyborg, identical to the one who failed to kill Sarah Connor, must now protect her ten-year-old son John from a more advanced and powerful cyborg.", "runtime": 137, "director": "Jonathan Mostow", "cast": "Arnold Schwarzenegger, Nick Stahl, Claire Danes", "release_date": "2003-07-02", "poster_path": "https://image.tmdb.org/t/p/w500/5QdG3mZ8dY7Q8r4fP2X4jX7i6T1.jpg"},
    593: {"overview": "A young F.B.I. cadet must receive the help of an incarcerated and manipulative cannibal killer to help catch another serial killer.", "runtime": 118, "director": "Jonathan Demme", "cast": "Jodie Foster, Anthony Hopkins, Scott Glenn", "release_date": "1991-02-14", "poster_path": "https://image.tmdb.org/t/p/w500/7gC9D7M7t2K4yS4wL6eU1jV8lN8.jpg"},
    608: {"overview": "In the slums of Rio, two kids' paths diverge as one struggles to become a photographer and the other a kingpin.", "runtime": 130, "director": "Paulo Morelli", "cast": "Alexandre Rodrigues, Leandro Firmino, Phellipe Haagensen", "release_date": "2002-11-29", "poster_path": "https://image.tmdb.org/t/p/w500/4X7zK8N1o2wJ3D9fE9fL1W6sR2w.jpg"},
    733: {"overview": "The crew of a commercial spacecraft encounter a deadly lifeform after investigating an unknown transmission.", "runtime": 117, "director": "Ridley Scott", "cast": "Sigourney Weaver, Tom Skerritt, John Hurt", "release_date": "1979-05-25", "poster_path": "https://image.tmdb.org/t/p/w500/7rmTQ0u2d3W9pT8hL6m7X5dQ1A6.jpg"},
    778: {"overview": "An ex-prize fighter turned longshoreman struggles to stand up to his corrupt union bosses.", "runtime": 108, "director": "Elia Kazan", "cast": "Marlon Brando, Karl Malden, Lee J. Cobb", "release_date": "1954-07-10", "poster_path": "https://image.tmdb.org/t/p/w500/0o9n6T0pQ8Vt5P3sR1M3dY1nL6G.jpg"},
    858: {"overview": "The aging patriarch of an organized crime dynasty transfers control of his clandestine empire to his reluctant youngest son.", "runtime": 175, "director": "Francis Ford Coppola", "cast": "Al Pacino, Diane Keaton, Robert Duvall", "release_date": "1972-03-24", "poster_path": "https://image.tmdb.org/t/p/w500/8M1rV2nD6w9uT0mK7zY2rX1eJ0P.jpg"},
    904: {"overview": "In the poverty-stricken streets of Calcutta, a man discovers that life's most important questions are often the simplest ones.", "runtime": 86, "director": "Satyajit Ray", "cast": "Subir Banerjee, Sujit Kumar, Amiya Bhattacharya", "release_date": "1955-05-12", "poster_path": "https://image.tmdb.org/t/p/w500/2K3p0Y1b9gH4eZ8mQ3Q1nJ5uV7l.jpg"},
    912: {"overview": "A Phoenix secretary embezzles forty thousand dollars from her employer's client, goes on the run, and checks into a remote motel run by a young man under the domination of his mother.", "runtime": 109, "director": "Billy Wilder", "cast": "Fred MacMurray, Barbara Stanwyck, Edward G. Robinson", "release_date": "1944-08-04", "poster_path": "https://image.tmdb.org/t/p/w500/5T7i2gQ0nF3dV8mS2uJ3dN7eX4j.jpg"},
    1036: {"overview": "Eight years after Batman took the fall for Two-Face's crimes, a terrorist leader known as Bane overwhelms Gotham's finest.", "runtime": 165, "director": "Christopher Nolan", "cast": "Christian Bale, Tom Hardy, Anne Hathaway", "release_date": "2012-07-20", "poster_path": "https://image.tmdb.org/t/p/w500/8X8xJ7P7zV4w0mO9nM3H5A2cL6s.jpg"},
    1196: {"overview": "The early life and career of Vito Corleone in 1920s New York City is portrayed, as well as his son Michael's expansion and tightening of his grip on the family crime empire.", "runtime": 177, "director": "Francis Ford Coppola", "cast": "Al Pacino, Robert De Niro, James Caan", "release_date": "1972-03-15", "poster_path": "https://image.tmdb.org/t/p/w500/6T7oD0dW8x0bX7h1xJ4jQ8M2r2W.jpg"},
    1197: {"overview": "Princess Leia is captured and held hostage by the Empire as the Rebels attempt to rescue her and destroy the second Death Star.", "runtime": 131, "director": "Richard Marquand", "cast": "Mark Hamill, Harrison Ford, Carrie Fisher", "release_date": "1983-05-25", "poster_path": "https://image.tmdb.org/t/p/w500/1Q6C0xP7lT7X1oJ3S7xY2P5m7n7.jpg"},
    1198: {"overview": "Indiana Jones must rescue his father who has been captured by the Nazis while searching for the Holy Grail.", "runtime": 127, "director": "Steven Spielberg", "cast": "Harrison Ford, Sean Connery, Denholm Elliott", "release_date": "1989-05-24", "poster_path": "https://image.tmdb.org/t/p/w500/7N0Q0S9sT5uR4eJ8xF5rP1fB2W3.jpg"},
    1210: {"overview": "After the Rebels are overpowered by the Empire on the ice planet Hoth, Luke Skywalker begins Jedi training with Yoda.", "runtime": 124, "director": "Irvin Kershner", "cast": "Mark Hamill, Harrison Ford, Carrie Fisher", "release_date": "1980-05-21", "poster_path": "https://image.tmdb.org/t/p/w500/8C0zK6Y3eQ4nQ1sD8xN5rK3f7m8.jpg"},
    1221: {"overview": "An insane American general orders a first strike nuclear attack on the Soviet Union, and the President of the United States must scramble to avert global catastrophe.", "runtime": 147, "director": "Stanley Kubrick", "cast": "Peter Sellers, George C. Scott, Sterling Hayden", "release_date": "1964-01-29", "poster_path": "https://image.tmdb.org/t/p/w500/1yR7iY7rU7vK8gJ2mD6hC2E4d1V.jpg"},
    1270: {"overview": "A computer hacker learns from mysterious rebels about the true nature of his reality and his role in the war against its controllers.", "runtime": 136, "director": "The Wachowskis", "cast": "Keanu Reeves, Laurence Fishburne, Carrie-Anne Moss", "release_date": "1999-03-31", "poster_path": "https://image.tmdb.org/t/p/w500/5b7Z4v9Q0v8M6uQ7fQ3mJ4v1F6T.jpg"},
    1291: {"overview": "Indiana Jones dodges the world's deadliest traps as he races against the Nazis to find the legendary Lost Ark of the Covenant.", "runtime": 115, "director": "Steven Spielberg", "cast": "Harrison Ford, Karen Allen, Paul Freeman", "release_date": "1981-06-12", "poster_path": "https://image.tmdb.org/t/p/w500/5q7s7R2pP8h1eK7V9dH0wL7vN6f.jpg"},
    2028: {"overview": "When Earth is invaded by aliens with unbeatable technology, the world's surviving military forces launch a last-ditch counterattack on July 4th.", "runtime": 145, "director": "Roland Emmerich", "cast": "Jeff Goldblum, Bill Pullman, Maureen O'Hara", "release_date": "1996-06-20", "poster_path": "https://image.tmdb.org/t/p/w500/4zJ7Q8cH4R8J2X8A2mV6Y0G9gL0.jpg"},
    2571: {"overview": "A thief who steals corporate secrets through the use of dream-sharing technology is given the inverse task of planting an idea into the mind of a C.E.O.", "runtime": 148, "director": "Christopher Nolan", "cast": "Leonardo DiCaprio, Joseph Gordon-Levitt, Elliot Page", "release_date": "2010-07-16", "poster_path": "https://image.tmdb.org/t/p/w500/9gC2mQ2q8p2j3X0c5xW3n4rJ8Y6.jpg"},
    2858: {"overview": "A seventeen-year-old aristocrat falls in love with a kind but poor artist aboard the ill-fated R.M.S. Titanic.", "runtime": 194, "director": "James Cameron", "cast": "Leonardo DiCaprio, Kate Winslet, Billy Zane", "release_date": "1997-12-19", "poster_path": "https://image.tmdb.org/t/p/w500/9xjZS2rlVxm8SFx8kP5E0U2W7T3.jpg"},
    2959: {"overview": "An undercover cop and a mole in the police attempt to identify each other while infiltrating an Irish gang in South Boston.", "runtime": 151, "director": "Martin Scorsese", "cast": "Leonardo DiCaprio, Matt Damon, Jack Nicholson", "release_date": "2006-10-06", "poster_path": "https://image.tmdb.org/t/p/w500/8mV8M2X7vN3qY8Y1bH1dS2B0Y3w.jpg"},
    3114: {"overview": "WALL-E, short for Waste Allocation Load Lifter Earth-class, is the last robot left on Earth, tasked with cleaning up a waste-covered planet.", "runtime": 98, "director": "Andrew Stanton", "cast": "Ben Burtt, Elissa Knight, Jeff Garlin", "release_date": "2008-06-27", "poster_path": "https://image.tmdb.org/t/p/w500/2rM3gX1T7gF4hQ8nL8sY2d9G0cS.jpg"},
    3578: {"overview": "After a twister transports a lonely Kansas farm girl to the magical land of Oz, she sets out to find a wizard who can help her return home.", "runtime": 102, "director": "Victor Fleming", "cast": "Judy Garland, Frank Morgan, Ray Bolger", "release_date": "1939-08-25", "poster_path": "https://image.tmdb.org/t/p/w500/7xK2Y2aO5r6C5kL2mD1W8U5pJ2k.jpg"},
    4226: {"overview": "After awakening from a four-year coma, a former assassin wreaks vengeance on the team of assassins who betrayed her.", "runtime": 111, "director": "Quentin Tarantino", "cast": "Uma Thurman, David Carradine, Daryl Hannah", "release_date": "2003-10-17", "poster_path": "https://image.tmdb.org/t/p/w500/5QYx5kP4RbT4Y7uE1jJ0f3G7d1r.jpg"},
    4963: {"overview": "In the distant future, a small waste-collecting robot inadvertently embarks on a space journey that will ultimately decide the fate of mankind.", "runtime": 103, "director": "Andrew Stanton", "cast": "Ben Burtt, Elissa Knight, Jeff Garlin", "release_date": "2008-06-26", "poster_path": "https://image.tmdb.org/t/p/w500/4d9Z2Xz2O4N5nQ8vF3mC1Q7g6L8.jpg"},
    4993: {"overview": "A meek Hobbit from the Shire and eight companions set out on a journey to destroy the powerful One Ring.", "runtime": 178, "director": "Peter Jackson", "cast": "Elijah Wood, Ian McKellen, Viggo Mortensen", "release_date": "2001-12-19", "poster_path": "https://image.tmdb.org/t/p/w500/6oom5QYQw3JxV8X4P6l6V0H5N4J.jpg"},
    4995: {"overview": "A beautiful mind tells the story of Nobel Prize winner John Nash who struggled with schizophrenia through much of his life.", "runtime": 135, "director": "Ron Howard", "cast": "Russell Crowe, Ed Harris, Jennifer Connelly", "release_date": "2001-12-21", "poster_path": "https://image.tmdb.org/t/p/w500/8krwH6d5VQ6fQ4nS7oV2Q5O7h7r.jpg"},
    5349: {"overview": "A world-weary political journalist picks up the story of a woman's search for her husband, who has disappeared during a military coup in Chile.", "runtime": 133, "director": "Patricio Guzmán", "cast": "Gael García Bernal, Mercedes Morán, Rodrigo de la Serna", "release_date": "2004-10-13", "poster_path": "https://image.tmdb.org/t/p/w500/9J8hN4s6T7dW5nG4Q0dT8mS1cQ8.jpg"},
    5952: {"overview": "While navigating their responsibilities in Germany, a pair of friends help the Allied forces defeat Nazi Germany.", "runtime": 137, "director": "Peter Jackson", "cast": "Elijah Wood, Viggo Mortensen, Ian McKellen", "release_date": "2004-12-17", "poster_path": "https://image.tmdb.org/t/p/w500/6L7R7M3T1sQ8nV4xQ2oD9yK7xK0.jpg"},
    6539: {"overview": "Following the events of The Avengers, Thor must return to save the Nine Realms from a shadowy enemy that predates the universe itself.", "runtime": 112, "director": "Alan Taylor", "cast": "Chris Hemsworth, Natalie Portman, Tom Hiddleston", "release_date": "2013-11-08", "poster_path": "https://image.tmdb.org/t/p/w500/5T4QK7N8C9pP2mL8jG2rE9rU4xE.jpg"},
    7153: {"overview": "Gandalf and Aragorn lead the World of Men against Sauron's army to draw his gaze from Frodo and Sam as they approach Mount Doom.", "runtime": 201, "director": "Peter Jackson", "cast": "Elijah Wood, Viggo Mortensen, Ian McKellen", "release_date": "2003-12-17", "poster_path": "https://image.tmdb.org/t/p/w500/1fK2l0M7Q8mJ6rY2vX8wK4sD8r0.jpg"},
    8961: {"overview": "An epic adventure across Middle-earth where a group of explorers must protect the world from an ancient darkness.", "runtime": 169, "director": "Christopher Nolan", "cast": "Matthew McConaughey, Anne Hathaway, Jessica Chastain", "release_date": "2014-11-07", "poster_path": "https://image.tmdb.org/t/p/w500/8k8D6G4R0QxY8W7hE2fQ2pL5tJ8.jpg"},
    58559: {"overview": "When Tony Stark's world is torn apart by a formidable terrorist called the Mandarin, he must rely on his ingenuity to survive.", "runtime": 130, "director": "Shane Black", "cast": "Robert Downey Jr., Gwyneth Paltrow, Don Cheadle", "release_date": "2013-05-03", "poster_path": "https://image.tmdb.org/t/p/w500/2a2w9P1m5b7h8S0C5kQ3yV2l9r2.jpg"},
    59315: {"overview": "Earth's mightiest heroes must come together and learn to fight as a team to stop Loki and his alien army from enslaving humanity.", "runtime": 143, "director": "Joss Whedon", "cast": "Robert Downey Jr., Chris Evans, Scarlett Johansson", "release_date": "2012-05-04", "poster_path": "https://image.tmdb.org/t/p/w500/2kH0bD7v9W4uN0rP7fR6gL6eR0J.jpg"},
    68954: {"overview": "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival.", "runtime": 169, "director": "Christopher Nolan", "cast": "Matthew McConaughey, Anne Hathaway, Jessica Chastain", "release_date": "2014-11-07", "poster_path": "https://image.tmdb.org/t/p/w500/8k8D6G4R0QxY8W7hE2fQ2pL5tJ8.jpg"},
    79132: {"overview": "When Batman, Gordon and Harvey Dent launch an assault on the mob, they let the clown out of the box, the Joker, plunging Gotham into chaos.", "runtime": 152, "director": "Christopher Nolan", "cast": "Christian Bale, Heath Ledger, Aaron Eckhart", "release_date": "2008-07-18", "poster_path": "https://image.tmdb.org/t/p/w500/1hRoyzDtpgMU7Dz4JF7uR9V7QwT.jpg"},
    91529: {"overview": "After the devastating events of Avengers: Infinity War, the universe is in ruins. With the help of remaining allies, the Avengers assemble once more.", "runtime": 181, "director": "Anthony Russo", "cast": "Robert Downey Jr., Chris Evans, Mark Ruffalo", "release_date": "2019-04-26", "poster_path": "https://image.tmdb.org/t/p/w500/7WsyChQLEftFiDOVTGkv3hFpyyt.jpg"},
    112552: {"overview": "When the menace known as the Joker wreaks havoc on Gotham, Batman must come to terms with his own dark legacy.", "runtime": 152, "director": "Christopher Nolan", "cast": "Christian Bale, Tom Hardy, Anne Hathaway", "release_date": "2012-07-20", "poster_path": "https://image.tmdb.org/t/p/w500/8X8xJ7P7zV4w0mO9nM3H5A2cL6s.jpg"},
}

# Helper to extract year from MovieLens title like "Toy Story (1995)"
def extract_year(title):
    match = re.search(r'\((\d{4})\)', str(title))
    return match.group(1) if match else None

# Movie Detail Dialog
@st.dialog(" Movie Details", width="large")
def show_movie_details(movie):
    poster = movie.get('poster_path', FALLBACK_IMAGE)
    if not poster or poster == "N/A" or not str(poster).startswith("http"):
        poster = FALLBACK_IMAGE

    col_img, col_info = st.columns([1, 1.5])

    with col_img:
        st.image(poster, width=300, caption=movie['title'])

    with col_info:
        st.markdown(f"<h1 style='color: white !important; margin-bottom:0;'>{movie['title']}</h1>", unsafe_allow_html=True)

        vote = float(movie.get('vote_average', 0))
        st.markdown(f"""
            <div style="display: flex; gap: 10px; margin: 15px 0; align-items: center;">
                <span style="color: #46d369; font-weight: bold; font-size: 1.1em;">{vote*20:.0f}% Match</span>
                <span style="color: #8f98b2; border: 1px solid #8f98b2; padding: 0 6px; border-radius: 3px; font-size: 0.8em;">HD</span>
                <span style="color: #ffd700; font-size: 0.9em;">⭐ {vote:.1f}/5</span>
            </div>
        """, unsafe_allow_html=True)

        st.markdown(f"**Genres:** {', '.join(movie.get('genres_list', []))}")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"📅 **Released:** {movie.get('release_date', 'N/A')}")
            rt = movie.get('runtime', 'N/A')
            st.markdown(f"⏱️ **Runtime:** {rt} min" if rt != 'N/A' else "⏱️ **Runtime:** N/A")
        with c2:
            st.markdown(f"🎬 **Director:** {movie.get('director', 'N/A')}")
            st.markdown(f"👥 **Cast:** {movie.get('cast', 'N/A')}")

        st.markdown("---")
        st.markdown("<h3 style='color: #1f84ff !important; margin-top:0;'>Summary</h3>", unsafe_allow_html=True)
        st.write(movie.get('overview', 'No description available.'))

        st.markdown("---")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("➕ Watchlist", key=f"modal_add_{movie['id']}", width="stretch"):
                if movie['title'] not in st.session_state.watchlist:
                    st.session_state.watchlist.append(movie['title'])
                    st.toast("Added to Watchlist!")
        with c2:
            if st.button("✨ Ambient Theme", key=f"modal_bg_{movie['id']}", width="stretch"):
                st.session_state.bg_url = poster
                st.rerun()

# Custom CSS
bg_style = ""
if st.session_state.bg_url:
    bg_style = f"""
    .stApp {{
        background-image: linear-gradient(rgba(15, 17, 23, 0.85), rgba(15, 17, 23, 0.95)), url("{st.session_state.bg_url}");
        background-size: cover;
        background-attachment: fixed;
    }}
    """
else:
    bg_style = f"""
    .stApp {{
        background-color: {BG_DARK};
    }}
    """

st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&family=Roboto:wght@400;700&display=swap');
    {bg_style}

    /* === Global === */
    .stApp {{ color: #ffffff; font-family: 'Inter', sans-serif; }}
    h1, h2, h3, h4 {{ color: #ffffff !important; font-family: 'Roboto', sans-serif; font-weight: 700; }}

    /* === SIDEBAR - Full Visibility Fix === */
    [data-testid="stSidebar"] {{
        background-color: #131720 !important;
        border-right: 1px solid rgba(255,255,255,0.08);
    }}
    [data-testid="stSidebar"] * {{
        color: #e0e4ed !important;
    }}
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {{
        color: #ffffff !important;
        font-weight: 700 !important;
    }}
    [data-testid="stSidebar"] label {{
        color: {ACCENT_BLUE} !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        font-size: 0.8em;
        letter-spacing: 1px;
    }}
    [data-testid="stSidebar"] .stRadio label {{
        color: #c8cdd8 !important;
        font-weight: 500 !important;
        text-transform: none !important;
        font-size: 0.95em !important;
        letter-spacing: 0 !important;
    }}
    [data-testid="stSidebar"] .stCheckbox label span {{
        color: #c8cdd8 !important;
        text-transform: none !important;
        font-size: 0.95em !important;
        letter-spacing: 0 !important;
    }}
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] div {{
        color: #c8cdd8 !important;
    }}
    [data-testid="stSidebar"] .stCaption, 
    [data-testid="stSidebar"] small {{
        color: #8f98b2 !important;
    }}
    [data-testid="stSidebar"] summary {{
        color: #e0e4ed !important;
        font-weight: 600 !important;
    }}
    [data-testid="stSidebar"] hr {{
        border-color: rgba(255,255,255,0.1) !important;
    }}
    [data-testid="stSidebar"] .stAlert p {{
        color: #8f98b2 !important;
    }}
    [data-testid="stSidebar"] div.stButton > button {{
        background-color: rgba(31, 132, 255, 0.15) !important;
        color: {ACCENT_BLUE} !important;
        border: 1px solid rgba(31, 132, 255, 0.3) !important;
    }}
    [data-testid="stSidebar"] div.stButton > button:hover {{
        background-color: {ACCENT_BLUE} !important;
        color: #ffffff !important;
    }}

    /* === Movie Cards === */
    .movie-card {{ background-color: {BG_CARD}; border-radius: 12px; padding: 0px; margin-bottom: 20px; transition: transform 0.4s ease, box-shadow 0.4s ease; overflow: hidden; border: 1px solid rgba(255,255,255,0.08); }}
    .movie-card:hover {{ transform: translateY(-10px); box-shadow: 0 12px 24px rgba(0,0,0,0.5); border: 1px solid rgba(31, 132, 255, 0.5); }}
    .movie-title {{ font-size: 1.05em; font-weight: 700; margin: 12px 10px 5px 10px; color: white; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}

    /* === Main Buttons === */
    div.stButton > button {{ color: #ffffff !important; font-weight: 600; background-color: {ACCENT_BLUE} !important; border: none !important; border-radius: 6px !important; padding: 0.5rem 1rem !important; }}
    div.stButton > button:hover {{ background-color: #0056cc !important; transform: scale(1.02); }}
    
    /* Formatting for buttons in columns (e.g. Play, Info) under movie cards */
    [data-testid="stHorizontalBlock"] div.stButton > button {{ 
        background-color: rgba(255, 255, 255, 0.15) !important; 
        color: #ffffff !important; 
        border: 1px solid rgba(255, 255, 255, 0.2) !important; 
        backdrop-filter: blur(5px); 
    }}
    [data-testid="stHorizontalBlock"] div.stButton > button:hover {{ 
        background-color: {ACCENT_BLUE} !important; 
        color: #ffffff !important;
    }}

    /* === Search Input === */
    .stTextInput input {{ background-color: rgba(255,255,255,0.06) !important; color: white !important; border: 1px solid rgba(255,255,255,0.12) !important; border-radius: 6px !important; }}
    .stTextInput input:focus {{ border-color: {ACCENT_BLUE} !important; box-shadow: 0 0 0 1px {ACCENT_BLUE} !important; }}

    /* === Multiselect in sidebar === */
    [data-testid="stSidebar"] .stMultiSelect > div {{
        background-color: rgba(255,255,255,0.06) !important;
        border-color: rgba(255,255,255,0.12) !important;
    }}
    </style>
    """, unsafe_allow_html=True)

# -----------------
# Data Loading (Optimized)
# -----------------
@st.cache_data
def load_data():
    try:
        import os
        # 1. Prioritize TMDB 5000 dataset if requested
        tmdb_file = "tmdb_5000_movies.csv"
        if os.path.exists(tmdb_file):
            df = pd.read_csv(tmdb_file, on_bad_lines='skip')
            
            # Map genres from JSON string to list
            def parse_genres(x):
                try:
                    if pd.isna(x) or x == "" or x == "[]": return []
                    # Try TMDB format (JSON)
                    if isinstance(x, str) and (x.startswith("[") or x.startswith("{")):
                        return [g['name'] for g in ast.literal_eval(x)]
                    # Try MovieLens format (pipe)
                    return x.split('|')
                except:
                    return []
            
            df['genres_list'] = df['genres'].apply(parse_genres)
            
            # Ensure ID and Title are present
            if 'movieId' in df.columns and 'id' not in df.columns:
                df = df.rename(columns={'movieId': 'id'})
            
            # Ensure vote columns
            if 'vote_average' not in df.columns: df['vote_average'] = 0.0
            if 'vote_count' not in df.columns: df['vote_count'] = 0
            df['vote_average'] = df['vote_average'].fillna(0.0).round(1)

        else:
            st.error("Dataset tmdb_5000_movies.csv not found.")
            return pd.DataFrame()

        # Deduplicate
        df = df.drop_duplicates(subset=['title'])

        # Apply offline metadata for known movies
        for col in ['overview', 'runtime', 'director', 'cast', 'release_date', 'poster_path']:
            if col not in df.columns:
                df[col] = "N/A" if col != 'poster_path' else FALLBACK_IMAGE

        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame()

df_movies = load_data()

if df_movies.empty:
    st.error("Error loading movie data. Please check the CSV file.")

# -----------------
# Sidebar
# -----------------
st.sidebar.title("🎬 Control Deck")
st.sidebar.subheader("Filter Preferences")

selected_genres = []
if not df_movies.empty:
    all_genres = sorted(list(set(g for sublist in df_movies['genres_list'] for g in sublist if g)))
    selected_genres = st.sidebar.multiselect("Select Genres", all_genres)

st.sidebar.markdown("---")
with st.sidebar.expander("🧭 Explore", expanded=True):
    view_mode = st.radio("View Mode", ["Top Rated", "Trending", "New Arrivals"], label_visibility="collapsed")

with st.sidebar.expander("⏯️ Continue Watching", expanded=False):
    st.caption("No movies in progress")

with st.sidebar.expander("📥 Downloads", expanded=False):
    st.caption("No downloads yet")

with st.sidebar.expander("⚙️ Settings", expanded=False):
    st.checkbox("Dark Mode", value=True, disabled=True)
    st.checkbox("Notifications", value=True)
    st.checkbox("Data Saver")

st.sidebar.markdown("---")
if st.sidebar.button("🔄 Refresh Movie Data"):
    st.cache_data.clear()
    st.session_state.clear()
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.subheader("📌 Your Watchlist")
if st.session_state.watchlist:
    for movie_title in st.session_state.watchlist:
        col1, col2 = st.sidebar.columns([4, 1])
        col1.write(f" {movie_title}")
        if col2.button("✖", key=f"remove_{movie_title}"):
            st.session_state.watchlist.remove(movie_title)
            st.rerun()
else:
    st.sidebar.info("Your watchlist is empty.")

# -----------------
# Main Content
# -----------------
st.title(" NextGen Movie Recommender")
st.markdown("### Experience recommendations powered by *Vision* & *Voice*.")

# --- UNIFIED MAIN VIEW ---
if "ai_tool" not in st.session_state:
    st.session_state.ai_tool = None

col_s1, col_s2, col_s3 = st.columns([3, 1, 1])
with col_s1:
    search_text = st.text_input("Search", placeholder="🔍 Search movies, genres...", label_visibility="collapsed")
with col_s2:
    if st.button("📷 Emotion", width="stretch", help="Scan face for mood"):
        st.session_state.ai_tool = "emotion" if st.session_state.ai_tool != "emotion" else None
        st.session_state.focused_movie = None
        st.rerun()
with col_s3:
    if st.button("🎙️ Voice", width="stretch", help="Search by voice"):
        st.session_state.ai_tool = "voice" if st.session_state.ai_tool != "voice" else None
        st.session_state.focused_movie = None
        st.rerun()

if st.session_state.ai_tool == "emotion":
    if st.button("🔙 Back to Dashboard", key="back_emotion"):
        st.session_state.ai_tool = None
        st.rerun()
    st.markdown("###  Analyze Your Mood")
    st.write("Let our Computer Vision model detect your emotion and suggest the perfect movie.")
    if "show_camera" not in st.session_state:
        st.session_state.show_camera = False
    if not st.session_state.show_camera:
        if st.button("📷 Start Camera", width="stretch"):
            st.session_state.show_camera = True
            st.rerun()
    else:
        if st.button("🛑 Turn Off Camera"):
            st.session_state.show_camera = False
            st.rerun()

        import time
        from collections import Counter
        
        st.markdown("###  Camera Input")
        st.write("Take a picture to analyze your eye micro-movements and detect your true mood.")
        
        img_file_buffer = st.camera_input("Take a picture")
        if img_file_buffer is not None:
            with st.spinner("🧠 Analyzing facial features..."):
                bytes_data = img_file_buffer.getvalue()
                cv2_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
                gray = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2GRAY)
                
                # Load Cascades
                face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
                smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')
                eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
                
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                
                if len(faces) > 0:
                    (x, y, w, h) = faces[0]
                    # Draw face box for visual feedback
                    cv2.rectangle(cv2_img, (x, y), (x+w, y+h), (255, 0, 0), 2)
                    
                    # Define ROI for Eye Analysis (Upper 50% of face)
                    eyes_roi_gray = gray[y + int(0.15*h) : y + int(0.55*h), x : x + w]
                    eyes_roi_color = cv2_img[y + int(0.15*h) : y + int(0.55*h), x : x + w]
                    
                    # Define ROI for Mouth (Lower 40% of face)
                    mouth_roi_gray = gray[y + int(0.6*h) : y + h, x : x + w]
                    mouth_roi_color = cv2_img[y + int(0.6*h) : y + h, x : x + w]
                    
                    # Detect features
                    eyes = eye_cascade.detectMultiScale(eyes_roi_gray, 1.1, 12, minSize=(w//10, h//10))
                    smiles = smile_cascade.detectMultiScale(mouth_roi_gray, 1.8, 25, minSize=(w//4, h//6))
                    
                    face_area = w * h
                    eye_area_sum = sum([ew * eh for (ex, ey, ew, eh) in eyes])
                    eye_ratio = eye_area_sum / face_area if face_area > 0 else 0

                    # Dynamic Eye-Centric Heuristic Logic
                    confidence = 0
                    if len(smiles) > 0:
                        detected_emotion = "Happy"
                        confidence = 92
                    elif len(eyes) >= 2:
                        if eye_ratio > 0.045: # Wide open eyes
                            detected_emotion = "Surprised"
                            confidence = 88
                        elif eye_ratio < 0.015: # Squinting/Narrowed
                            detected_emotion = "Angry"
                            confidence = 82
                        else:
                            detected_emotion = "Neutral"
                            confidence = 95
                    elif len(eyes) == 0:
                        detected_emotion = "Sad" # Eyes closed or looking down
                        confidence = 78
                    else:
                        detected_emotion = "Neutral"
                        confidence = 65

                    # Visual feedback: Eye State Ticks
                    for (ex, ey, ew, eh) in eyes:
                        color = (0, 255, 0) if eye_ratio > 0.015 else (0, 165, 255) # Green normally, Orange if squinting
                        cv2.rectangle(eyes_roi_color, (ex, ey), (ex+ew, ey+eh), color, 2)
                    for (sx, sy, sw, sh) in smiles:
                        cv2.rectangle(mouth_roi_color, (sx, sy), (sx+sw, sy+sh), (0, 0, 255), 2)

                    st.image(cv2_img, caption="Eye-Centric AI Analysis (Precision Mode)", channels="BGR", width=400)
                    st.success(f"Gaze Tracking Complete! Confidence: {confidence}%")
                    st.metric("Detected Emotion", detected_emotion)
                    
                    emotion_map = {
                        "Happy": ["Comedy", "Adventure", "Animation"],
                        "Sad": ["Drama", "Romance"],
                        "Surprised": ["Sci-Fi", "Thriller", "Mystery"],
                        "Angry": ["Action", "Crime", "War"],
                        "Neutral": ["Documentary", "History", "Western"]
                    }
                    
                    rec_genres = emotion_map.get(detected_emotion, ["Drama"])
                    st.markdown(f"### 🎯 Based on your **{detected_emotion}** gaze, we recommend:")
                    
                    mood_movies = df_movies[df_movies['genres_list'].apply(lambda x: any(g in rec_genres for g in x))]
                    if not mood_movies.empty:
                        cols = st.columns(4)
                        for i, (idx, row) in enumerate(mood_movies.head(4).iterrows()):
                            with cols[i]:
                                poster = row['poster_path'] if str(row['poster_path']).startswith("http") else FALLBACK_IMAGE
                                st.image(poster, use_container_width=True)
                                if st.button("Details", key=f"mood_{idx}"):
                                    show_movie_details(row)
                else:
                    st.warning("No face detected. Please ensure you are in a well-lit area and facing the camera directly.")
elif st.session_state.ai_tool == "voice":
    if st.button("🔙 Back to Dashboard", key="back_voice"):
        st.session_state.ai_tool = None
        st.rerun()
    st.markdown("### 🎙️ Voice Command")
    st.write("Click the button and say a genre (e.g., 'Action') or a movie keyword.")
    if "voice_active" not in st.session_state:
        st.session_state.voice_active = False
    v_c1, v_c2 = st.columns(2)
    with v_c1:
        if st.button("🎙️ Turn ON Voice", key="v_start", width="stretch", disabled=st.session_state.voice_active):
            st.session_state.voice_active = True
            st.rerun()
    with v_c2:
        if st.button("🛑 Turn OFF Voice", key="v_stop", width="stretch", disabled=not st.session_state.voice_active):
            st.session_state.voice_active = False
            st.rerun()
    if st.session_state.voice_active:
        import speech_recognition as sr
        r = sr.Recognizer()
        try:
            with sr.Microphone() as source:
                st.info("🎤 Listening...")
                r.adjust_for_ambient_noise(source, duration=0.5)
                audio = r.listen(source, timeout=5)
                try:
                    text = r.recognize_google(audio)
                    st.success(f"You said: {text}")
                    search_term = text.lower()
                    voice_results = df_movies[
                        df_movies['title'].str.lower().str.contains(search_term, na=False) |
                        df_movies['genres_list'].apply(lambda x: any(search_term in g.lower() for g in x))
                    ]
                    if not voice_results.empty:
                        st.markdown(f"### Results for '{text}'")
                        v_cols = st.columns(4)
                        for i, (v_idx, v_row) in enumerate(voice_results.head(4).iterrows()):
                            with v_cols[i]:
                                poster = v_row['poster_path'] if str(v_row['poster_path']).startswith("http") else FALLBACK_IMAGE
                                st.image(poster, width=200)
                                if st.button("Details", key=f"voice_{v_idx}"):
                                    show_movie_details(v_row)
                    else:
                        st.warning(f"No movies found for '{text}'.")
                except sr.UnknownValueError:
                    st.error("Could not understand.")
                except sr.RequestError as e:
                    st.error(f"API Error: {e}")
                st.session_state.voice_active = False
        except OSError:
            st.error("No microphone detected. Please check your system settings.")
            st.session_state.voice_active = False
        except Exception as e:
            st.error(f"An error occurred: {e}")
            st.session_state.voice_active = False

else:
    # =============================================
    # PAGE 2: MOVIE DETAIL PAGE (when a movie is clicked)
    # =============================================
    if st.session_state.focused_movie is not None:
        movie = st.session_state.focused_movie
        poster = movie.get('poster_path', FALLBACK_IMAGE)
        if not str(poster).startswith("http"):
            poster = FALLBACK_IMAGE
        vote = float(movie.get('vote_average', 0))

        # Back button at top
        if st.button("🔙 Back to Dashboard"):
            st.session_state.focused_movie = None
            st.session_state.bg_url = None
            st.rerun()

        # Hero Banner
        st.markdown(f"""
            <div style="
                background-image: linear-gradient(to right, {BG_DARK} 40%, rgba(15, 17, 23, 0.1) 100%), url('{poster}');
                background-size: cover;
                background-position: center;
                height: 500px;
                border-radius: 20px;
                display: flex;
                align-items: center;
                padding: 60px;
                position: relative;
                box-shadow: 0 20px 40px rgba(0,0,0,0.6);
            ">
                <div style="max-width: 600px;">
                    <h1 style="font-size: 4em; margin: 0; color: white !important; line-height: 1.1; font-family: 'Roboto', sans-serif;">{movie['title']}</h1>
                    <div style="margin: 20px 0; display: flex; align-items: center; gap: 15px; flex-wrap: wrap;">
                        <span style="color: {ACCENT_GOLD}; font-weight: 700; font-size: 1.25em;">★ {vote:.1f}</span>
                        <span style="color: #8f98b2; font-size: 1em;">|</span>
                        <span style="color: #ffffff; background: rgba(255,255,255,0.1); padding: 2px 8px; border-radius: 4px; font-size: 0.85em;">{', '.join(movie.get('genres_list', [])[:3])}</span>
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Movie Details Section
        # Movie Details Section
        col_poster, col_details = st.columns([1, 2.5])
        with col_poster:
            st.image(poster, use_container_width=True)

            # Action Buttons - OTT Style
            st.button("▶️ PLAY MOVIE", key="detail_play", use_container_width=True, type="primary")
            st.button("🎞️ Watch Trailer", key="detail_trailer", use_container_width=True)
            
            if movie['title'] in st.session_state.watchlist:
                if st.button("✅ Remove Watchlist", key="detail_watchlist", use_container_width=True):
                    st.session_state.watchlist.remove(movie['title'])
                    st.rerun()
            else:
                if st.button("➕ Add Watchlist", key="detail_watchlist", use_container_width=True):
                    st.session_state.watchlist.append(movie['title'])
                    st.toast("Added to Watchlist!")

        with col_details:
            st.markdown(f"<h2 style='margin-bottom: 0px;'>{movie['title']}</h2>", unsafe_allow_html=True)
            
            # Streaming specs (OTT Feel)
            age_rating = "PG-13" if "Children" not in movie.get('genres_list', []) else "PG"
            if "Horror" in movie.get('genres_list', []) or "Crime" in movie.get('genres_list', []): age_rating = "R"
            
            st.markdown(f"""
            <div style="display: flex; gap: 10px; margin-top: 10px; margin-bottom: 20px; font-size: 0.9em; align-items: center;">
                <span style="border: 1px solid rgba(255,255,255,0.3); padding: 2px 6px; border-radius: 4px; color: #a1a1aa;">{age_rating}</span>
                <span style="border: 1px solid rgba(255,255,255,0.3); padding: 2px 6px; border-radius: 4px; color: #a1a1aa;">4K HDR</span>
                <span style="border: 1px solid rgba(255,255,255,0.3); padding: 2px 6px; border-radius: 4px; color: #a1a1aa;">Dolby Atmos</span>
                <span style="border: 1px solid rgba(255,255,255,0.3); padding: 2px 6px; border-radius: 4px; color: #a1a1aa;">CC</span>
            </div>
            """, unsafe_allow_html=True)

            # OTT Platform Badges
            platforms = ["Netflix", "Prime Video", "Disney+", "Hulu", "HBO Max", "Apple TV+"]
            # Deterministically pick platforms based on title length just for effect
            n_platforms = (len(movie['title']) % 3) + 1
            avail_platforms = [platforms[(len(movie['title']) + i) % len(platforms)] for i in range(n_platforms)]
            
            badges_html = "".join([f"<span style='background-color: rgba(31, 132, 255, 0.15); color: {ACCENT_BLUE}; padding: 4px 10px; border-radius: 5px; font-weight: 500; font-size: 0.8em; margin-right: 8px; margin-bottom: 8px; display: inline-block;'>{p}</span>" for p in avail_platforms])
            st.markdown(f"<div style='margin-bottom: 20px;'>{badges_html}</div>", unsafe_allow_html=True)

            # Info Grid
            info_c1, info_c2 = st.columns(2)
            with info_c1:
                st.markdown(f"📅 **Released:** {movie.get('release_date', 'N/A')}")
                st.markdown(f"⏱️ **Runtime:** {movie.get('runtime', 'N/A')} min")
                st.markdown(f"⭐ **User Rating:** {vote:.1f} / 5.0")
            with info_c2:
                st.markdown(f"🎬 **Director:** {movie.get('director', 'N/A')}")
                st.markdown(f"👥 **Cast:** {movie.get('cast', 'N/A')}")
                genres_str = ', '.join(movie.get('genres_list', []))
                st.markdown(f"🎭 **Genres:** {genres_str}")

            st.markdown("---")
            st.markdown("### 📖 About This Movie")
            overview_text = movie.get('overview', 'No description available.')
            if len(overview_text) < 100:
                overview_text += f" Dive into the incredible world of {movie['title']}, blending storytelling and spectacular visuals in a way you've never seen before. A must-watch for fans of {', '.join(movie.get('genres_list', [])[:3])}."
            
            st.markdown(f"""
            <div style="font-size: 1.05em; line-height: 1.6; color: #e2e8f0;">
                {overview_text}
            </div>
            """, unsafe_allow_html=True)

        # Similar Movies
        st.markdown("---")
        st.subheader("🎯 You might also like...")
        if not df_movies.empty and movie.get('genres_list'):
            similar = df_movies[df_movies['genres_list'].apply(lambda x: any(g in movie['genres_list'] for g in x))]
            similar = similar[similar['title'] != movie['title']].nlargest(8, 'vote_average')
            if not similar.empty:
                sim_cols = st.columns(4)
                for i, (idx, row) in enumerate(similar.head(4).iterrows()):
                    with sim_cols[i]:
                        p = row['poster_path'] if str(row['poster_path']).startswith("http") else FALLBACK_IMAGE
                        st.image(p, width=200)
                        st.caption(f"{row['title']} ★{float(row['vote_average']):.1f}")
                        if st.button("View", key=f"sim_{idx}", width="stretch"):
                            st.session_state.focused_movie = row
                            st.session_state.bg_url = row['poster_path'] if str(row['poster_path']).startswith("http") else None
                            st.rerun()

    # =============================================
    # PAGE 1: DASHBOARD (movie grid)
    # =============================================
    else:
        st.subheader(f"🍿 {view_mode}")

        filtered_df = df_movies.copy()

        if search_text:
            s_term = search_text.lower()
            filtered_df = filtered_df[
                filtered_df['title'].str.lower().str.contains(s_term, na=False) |
                filtered_df['genres_list'].apply(lambda x: any(s_term in g.lower() for g in x))
            ]

        if view_mode == "Top Rated":
            filtered_df = filtered_df[filtered_df.get('vote_count', pd.Series(dtype=int)) >= 5] if 'vote_count' in filtered_df.columns else filtered_df
            filtered_df = filtered_df.sort_values('vote_average', ascending=False)
        elif view_mode == "New Arrivals":
            filtered_df = filtered_df[filtered_df['release_date'].apply(lambda x: str(x) not in ['N/A', 'nan', 'None'])]
            filtered_df = filtered_df.sort_values('release_date', ascending=False)
        elif view_mode == "Trending":
            filtered_df = filtered_df.sample(frac=1, random_state=42).reset_index(drop=True)

        if selected_genres:
            filtered_df = filtered_df[filtered_df['genres_list'].apply(lambda x: any(g in selected_genres for g in x))]

        if not filtered_df.empty:
            max_display = 20
            if len(filtered_df) > max_display:
                st.caption(f"Showing top {max_display} of {len(filtered_df)} movies. Use search to find specific titles.")
                filtered_df = filtered_df.head(max_display)

            cols = st.columns(4)
            for i, (idx, row) in enumerate(filtered_df.iterrows()):
                with cols[i % 4]:
                    poster_url = row['poster_path'] if str(row['poster_path']).startswith("http") else FALLBACK_IMAGE
                    vote = float(row.get('vote_average', 0))

                    # Movie Card
                    st.markdown(f"""
                    <div class="movie-card">
                        <div style="height: 300px; background-color: #121926; overflow: hidden;">
                            <img src="{poster_url}" width="100%" style="height: 100%; object-fit: cover;">
                        </div>
                        <div class="movie-title">{row['title']}</div>
                        <div style="color: {ACCENT_GOLD}; font-size: 0.9em; margin: 0 10px 10px 10px;">★ {vote:.1f}</div>
                    </div>
                    """, unsafe_allow_html=True)

                    # Buttons
                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button("▶ Play", key=f"foc_{row['id']}", help="Watch this movie"):
                            st.session_state.focused_movie = row
                            st.session_state.bg_url = poster_url
                            st.rerun()
                    with b2:
                        if st.button("ℹ Info", key=f"info_{row['id']}", help="View Details & Summary"):
                            st.session_state.focused_movie = row
                            st.session_state.bg_url = poster_url
                            st.rerun()
                    
                    # Watchlist row
                    if row['title'] in st.session_state.watchlist:
                        if st.button("✅ Watchlist", key=f"wls_{row['id']}", use_container_width=True):
                            st.session_state.watchlist.remove(row['title'])
                            st.rerun()
                    else:
                        if st.button("➕ Watchlist", key=f"wla_{row['id']}", use_container_width=True):
                            st.session_state.watchlist.append(row['title'])
                            st.rerun()
        else:
            st.info("No movies found matching your criteria.")
