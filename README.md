# Movie Recommendation System

## ITCS 6162 - Data Mining Programming Assignment 1

A comprehensive implementation of three different movie recommendation algorithms using the MovieLens 100K dataset.

---

## 📋 Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Implementation](#implementation)
- [Usage](#usage)
- [Results](#results)
- [Technologies Used](#technologies-used)
- [Author](#author)

---

## 🎯 Overview

This project implements three distinct recommendation approaches:

1. **User-Based Collaborative Filtering** - Finds similar users and recommends movies they enjoyed
2. **Item-Based Collaborative Filtering** - Recommends movies similar to ones user already liked
3. **Graph-Based Random Walk (Pixie-Inspired)** - Discovers recommendations through network exploration

---

## 📊 Dataset

**MovieLens 100K Dataset**
- **Users:** 943
- **Movies:** 1,682
- **Ratings:** 100,000
- **Scale:** 1-5 stars
- **Sparsity:** 93.7%

### Files Used:
- `u.data` - User ratings (user_id, movie_id, rating, timestamp)
- `u.item` - Movie metadata (movie_id, title, release_date)
- `u.user` - User demographics (user_id, age, gender, occupation)

---

## 🚀 Installation

### Prerequisites
```bash
Python 3.7+
Jupyter Notebook
```

### Required Libraries
```bash
pip install pandas numpy scikit-learn
```

### Dataset Download
```bash
wget http://files.grouplens.org/datasets/movielens/ml-100k.zip
unzip ml-100k.zip
```

---

## 📁 Project Structure

```
movie-recommendation/
│
├── Programming_Assignment-1.ipynb    # Main Jupyter notebook
├── ml-100k/                          # Dataset folder
│   ├── u.data
│   ├── u.item
│   └── u.user
├── ratings.csv                       # Processed ratings
├── movies.csv                        # Processed movies
├── users.csv                         # Processed users
├── Movie_Recommendation_Report.pdf   # Technical report
├── Pixie_Algorithm_Explanation.pdf  # Algorithm explanation
└── README.md                         # This file
```

---

## 🛠️ Implementation

### Part 1: Data Preprocessing

```python
# Load datasets
ratings = pd.read_csv('ml-100k/u.data', sep='\t', 
                      names=['user_id', 'movie_id', 'rating', 'timestamp'])
movies = pd.read_csv('ml-100k/u.item', sep='|', usecols=[0,1,2],
                     names=['movie_id', 'title', 'release_date'], 
                     encoding='latin-1')
users = pd.read_csv('ml-100k/u.user', sep='|', usecols=[0,1,2,3],
                    names=['user_id', 'age', 'gender', 'occupation'])

# Convert timestamps
ratings['timestamp'] = pd.to_datetime(ratings['timestamp'], unit='s')

# Create user-movie matrix
user_movie_matrix = ratings.pivot(index='user_id', 
                                   columns='movie_id', 
                                   values='rating')
```

### Part 2: User-Based Collaborative Filtering

```python
from sklearn.metrics.pairwise import cosine_similarity

# Compute user similarity
user_similarity = cosine_similarity(user_movie_matrix.fillna(0))
user_sim_df = pd.DataFrame(user_similarity, 
                           index=user_movie_matrix.index,
                           columns=user_movie_matrix.index)

# Recommendation function
def recommend_movies_for_user(user_id, num=5):
    # Get similar users
    similar_users = user_sim_df[user_id].sort_values(ascending=False)[1:]
    
    # Calculate weighted ratings
    similar_users_ratings = user_movie_matrix.loc[similar_users.index]
    weighted_ratings = similar_users_ratings.multiply(similar_users, axis=0).sum()
    avg_ratings = weighted_ratings / similar_users.sum()
    
    # Filter and rank
    user_rated_movies = user_movie_matrix.loc[user_id].dropna().index
    recommendations = avg_ratings.drop(user_rated_movies, errors='ignore')
    top_recommendations = recommendations.sort_values(ascending=False).head(num)
    
    # Return results
    return format_results(top_recommendations)
```

### Part 3: Item-Based Collaborative Filtering

```python
# Compute item similarity
item_similarity = cosine_similarity(user_movie_matrix.T.fillna(0))
item_sim_df = pd.DataFrame(item_similarity,
                           index=user_movie_matrix.columns,
                           columns=user_movie_matrix.columns)

# Recommendation function
def recommend_movies(movie_name, num=5):
    movie_id = movies[movies['title'] == movie_name].iloc[0]['movie_id']
    similar_movies = item_sim_df[movie_id].sort_values(ascending=False)[1:num+1]
    return format_results(similar_movies)
```

### Part 4: Graph-Based Random Walk

```python
import random

# Build bipartite graph
graph = {}
for _, row in ratings.iterrows():
    user, movie = row['user_id'], row['movie_id']
    graph.setdefault(user, set()).add(movie)
    graph.setdefault(movie, set()).add(user)

# Random walk recommendation
def weighted_pixie_recommend(user_id, walk_length=15, num=5):
    movie_visits = {}
    current_node = user_id
    
    for _ in range(walk_length):
        neighbors = list(graph[current_node])
        if not neighbors:
            break
        current_node = random.choice(neighbors)
        
        if isinstance(current_node, int) and current_node in movies['movie_id'].values:
            movie_visits[current_node] = movie_visits.get(current_node, 0) + 1
    
    sorted_movies = sorted(movie_visits.items(), key=lambda x: x[1], reverse=True)
    return format_results(sorted_movies[:num])
```

---

## 💻 Usage

### Basic Usage

```python
# User-based recommendations
print(recommend_movies_for_user(10, num=5))

# Item-based recommendations
print(recommend_movies("Jurassic Park (1993)", num=5))

# Random walk recommendations
print(weighted_pixie_recommend(1, walk_length=15, num=5))
```

### Example Outputs

**User-Based (User 10):**
```
Ranking | Movie Name
1       | In the Company of Men (1997)
2       | Misérables, Les (1995)
3       | Thin Blue Line, The (1988)
4       | Braindead (1992)
5       | Boys, Les (1997)
```

**Item-Based (Jurassic Park):**
```
Ranking | Movie Name
1       | Top Gun (1986)
2       | Empire Strikes Back, The (1980)
3       | Raiders of the Lost Ark (1981)
4       | Indiana Jones and the Last Crusade (1989)
5       | Speed (1994)
```

**Random Walk (User 1):**
```
Ranking | Movie Name
1       | My Own Private Idaho (1991)
2       | Aladdin (1992)
3       | 12 Angry Men (1957)
4       | Happy Gilmore (1996)
5       | Copycat (1995)
```

---

## 📈 Results

### Performance Comparison

| Method | Preprocessing Time | Query Time | Diversity | Explainability |
|--------|-------------------|------------|-----------|----------------|
| User-Based | ~2.5s | ~0.05s | Medium | Medium |
| Item-Based | ~1.8s | ~0.03s | Low | High |
| Random Walk | ~8s | ~0.02s | High | Low |

### Key Findings

- **User-Based:** Best for personalized recommendations from similar users
- **Item-Based:** Most stable and explainable, ideal for "more like this"
- **Random Walk:** Highest diversity and serendipity, discovers hidden connections

---

## 🔧 Technologies Used

- **Python 3.8+**
- **Pandas** - Data manipulation and analysis
- **NumPy** - Numerical computations
- **Scikit-learn** - Cosine similarity calculations
- **Jupyter Notebook** - Interactive development environment

---

## 📝 Key Formulas

### Cosine Similarity
```
similarity(u, v) = (u · v) / (||u|| × ||v||)
```

### Weighted Rating Prediction
```
predicted_rating = Σ(similarity × rating) / Σ(similarity)
```

### Random Walk Visit Score
```
score(movie) = count(visits to movie during walks)
```

---

## 🎓 Academic Context

**Course:** ITCS 6162 - Data Mining  
**Institution:** UNC Charlotte  
**Assignment:** Programming Assignment 1  
**Topic:** Collaborative Filtering and Graph-Based Recommendations

---

## 📚 References

1. Sarwar, B., et al. (2001). Item-based collaborative filtering recommendation algorithms.
2. Eksombatchai, C., et al. (2018). Pixie: A system for recommending 3+ billion items to 200+ million users in real-time.
3. Harper, F. M., & Konstan, J. A. (2015). The MovieLens datasets: History and context.

---

## 🤝 Contributing

This is an academic project. For suggestions or improvements:
1. Fork the repository
2. Create a feature branch
3. Submit a pull request

---

## 📄 License

This project is created for educational purposes as part of ITCS 6162 coursework.

---

## 👤 Author

**Devanand Nagendrababu**  
Student ID: 801395558  
Email: dnagendr@charlotte.edu  
Course: ITCS 6162 - Data Mining  
Semester: Fall 2025

