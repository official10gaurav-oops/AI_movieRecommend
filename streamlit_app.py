# ============================================================
# AI MOVIE RECOMMENDATION SYSTEM -- Premium Netflix-Style UI
# Backend logic is UNCHANGED. Only frontend is redesigned.
# ============================================================

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

# Backend Imports (unchanged) -----------------------------------
from recommendation import recommend
from collaborative import collaborative_recommend, predict_movie_rating
from hybrid import hybrid_recommend
from tmdb_api import fetch_poster as _fetch_poster

@st.cache_data(show_spinner=False)
def get_cached_poster(movie_name):
    try:
        return _fetch_poster(movie_name)
    except Exception:
        return None

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="CineAI - AI Movie Recommendation System",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# GLOBAL CSS -- Netflix/IMDb Cinematic Design System
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
:root{--bg-primary:#0F0F0F;--bg-secondary:#1A1A1A;--bg-card:#1F1F1F;
  --accent:#E50914;--accent-hover:#B20710;--accent-glow:rgba(229,9,20,0.35);
  --text-primary:#FFFFFF;--text-secondary:#B3B3B3;--text-muted:#6B6B6B;
  --border:rgba(255,255,255,0.08);--transition:all 0.3s cubic-bezier(0.4,0,0.2,1);}
*{box-sizing:border-box;}
html,body,.stApp{background-color:var(--bg-primary)!important;
  font-family:'Inter',-apple-system,BlinkMacSystemFont,sans-serif!important;
  color:var(--text-primary)!important;}
#MainMenu,footer,header{visibility:hidden!important;}
.stDeployButton{display:none!important;}
[data-testid="stToolbar"]{display:none!important;}
.stDecoration{display:none!important;}
.block-container{padding-top:0!important;padding-bottom:3rem!important;max-width:1400px!important;}
[data-testid="stSidebar"]{background:var(--bg-secondary)!important;
  border-right:1px solid var(--border)!important;}
div[data-baseweb="select"]>div{background-color:#2A2A2A!important;
  border:1px solid var(--border)!important;border-radius:10px!important;
  color:var(--text-primary)!important;transition:var(--transition)!important;}
div[data-baseweb="select"]>div:hover{border-color:var(--accent)!important;
  box-shadow:0 0 12px var(--accent-glow)!important;}
div[data-baseweb="popover"]{background-color:#2A2A2A!important;
  border:1px solid var(--border)!important;border-radius:10px!important;}
div.stButton>button{background:linear-gradient(135deg,#E50914 0%,#C50812 100%)!important;
  color:#FFFFFF!important;border:none!important;border-radius:50px!important;
  padding:14px 48px!important;font-size:1rem!important;font-weight:700!important;
  letter-spacing:0.05em!important;text-transform:uppercase!important;
  cursor:pointer!important;transition:var(--transition)!important;
  box-shadow:0 4px 20px var(--accent-glow)!important;}
div.stButton>button:hover{background:linear-gradient(135deg,#FF1A25 0%,#E50914 100%)!important;
  box-shadow:0 6px 30px rgba(229,9,20,0.55)!important;
  transform:translateY(-2px) scale(1.03)!important;color:#FFFFFF!important;}
div.stButton>button:active{transform:translateY(0) scale(0.98)!important;}
[data-testid="metric-container"]{background:rgba(255,255,255,0.04)!important;
  border:1px solid var(--border)!important;border-radius:12px!important;
  padding:12px!important;margin-bottom:8px!important;transition:var(--transition)!important;}
[data-testid="metric-container"]:hover{border-color:var(--accent)!important;
  background:rgba(229,9,20,0.06)!important;}
::-webkit-scrollbar{width:6px;}
::-webkit-scrollbar-track{background:var(--bg-primary);}
::-webkit-scrollbar-thumb{background:#333;border-radius:3px;}
::-webkit-scrollbar-thumb:hover{background:var(--accent);}
@keyframes fadeInUp{from{opacity:0;transform:translateY(24px);}to{opacity:1;transform:translateY(0);}}
@keyframes pulseGlow{0%,100%{opacity:1;}50%{opacity:0.4;}}
.fade-in{animation:fadeInUp 0.6s ease both;}
</style>
""", unsafe_allow_html=True)

# ============================================================
# DATA LOADING (cached for performance)
# ============================================================
@st.cache_data
def load_movies():
    return pd.read_csv("data/movies.csv")

@st.cache_data
def load_ratings():
    return pd.read_csv("data/ratings.csv")

movies = load_movies()
ratings = load_ratings()

# ============================================================
# SESSION STATE (persist across reruns)
# ============================================================
_defaults = {
    "recommendations": None,
    "predicted_rating": None,
    "rec_type": "Content Based",
    "selected_movie": movies["title"].values[0],
    "active_page": "Home",
}
for k, v in _defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ============================================================
# GENRE COLOUR MAP
# ============================================================
GENRE_COLORS = {
    "Action":"#FF6B35","Adventure":"#F7931E","Animation":"#8BC34A",
    "Children":"#4FC3F7","Comedy":"#FFD54F","Crime":"#CE93D8",
    "Documentary":"#80CBC4","Drama":"#EF9A9A","Fantasy":"#B39DDB",
    "Film-Noir":"#78909C","Horror":"#EF5350","IMAX":"#29B6F6",
    "Musical":"#F48FB1","Mystery":"#A5D6A7","Romance":"#F06292",
    "Sci-Fi":"#4DD0E1","Thriller":"#FF8A65","War":"#A1887F","Western":"#FFCC02",
}

# ============================================================
# HELPER COMPONENTS
# ============================================================

def genre_badge(genre_str):
    """Return HTML colour-coded genre pill badges."""
    if not genre_str or str(genre_str) == "(no genres listed)":
        return ('<span style="background:#333;color:#aaa;padding:3px 10px;'
                'border-radius:20px;font-size:0.7rem;">Unknown</span>')
    badges = []
    for g in str(genre_str).split("|")[:3]:
        g = g.strip()
        c = GENRE_COLORS.get(g, "#555")
        badges.append(
            f'<span style="background:{c}22;color:{c};border:1px solid {c}55;'
            f'padding:3px 10px;border-radius:20px;font-size:0.68rem;font-weight:600;">{g}</span>'
        )
    return " ".join(badges)


def star_html(rating, mx=5.0):
    """Return HTML star rating display."""
    f = int(round((rating / mx) * 5))
    return (f'<span style="color:#FFD700;font-size:0.85rem;letter-spacing:1px;">'
            + "\u2605" * f + "\u2606" * (5 - f) + "</span>")


def movie_card(rank, name, genre, pred, score=None, poster_url=None, delay=0):
    """Build a full HTML movie recommendation card."""
    # Similarity score badge (content-based only)
    sc_html = ""
    if score is not None:
        sc = "#4CAF50" if score >= 70 else "#FF9800" if score >= 40 else "#F44336"
        sc_html = (
            f'<div style="display:flex;align-items:center;gap:6px;margin-top:6px;">'
            f'<span style="color:#B3B3B3;font-size:0.72rem;">Similarity</span>'
            f'<span style="background:{sc}22;color:{sc};border:1px solid {sc}55;'
            f'padding:2px 8px;border-radius:20px;font-size:0.7rem;font-weight:700;">{score}%</span></div>'
        )
    rc = "#4CAF50" if pred >= 4 else "#FF9800" if pred >= 3 else "#E50914"
    esc_open  = "this.style.transform='translateY(-6px) scale(1.02)';"
    esc_open += "this.style.borderColor='rgba(229,9,20,0.5)';"
    esc_open += "this.style.boxShadow='0 16px 40px rgba(0,0,0,0.85),0 0 25px rgba(229,9,20,0.35)';"
    esc_close = "this.style.transform=\'\';this.style.borderColor=\'rgba(255,255,255,0.07)\';this.style.boxShadow=\'\'"
    
    # Poster HTML block
    if poster_url:
        poster_html = f'<div style="width:100%;height:260px;overflow:hidden;border-radius:12px;margin-bottom:12px;position:relative;background:#141414;">' \
                      f'<img src="{poster_url}" style="width:100%;height:100%;object-fit:cover;transition:var(--transition);"' \
                      f' onerror="this.src=\'https://images.unsplash.com/photo-1594909122845-11baa439b7bf?q=80&w=300&auto=format&fit=crop\';"></div>'
    else:
        # Fallback gorgeous gradient card background
        poster_html = f'<div style="width:100%;height:260px;overflow:hidden;border-radius:12px;margin-bottom:12px;' \
                      f'background:linear-gradient(135deg,#E50914 0%,#2C0205 100%);display:flex;align-items:center;justify-content:center;' \
                      f'position:relative;border:1px solid rgba(229,9,20,0.15);">' \
                      f'<span style="font-size:3.5rem;opacity:0.35;">🎬</span>' \
                      f'<div style="position:absolute;bottom:10px;left:10px;right:10px;text-align:center;' \
                      f'font-size:0.75rem;color:rgba(255,255,255,0.6);font-weight:600;text-transform:uppercase;letter-spacing:0.05em;">' \
                      f'No Poster Available</div></div>'
                      
    return (
        f'<div class="fade-in" style="animation-delay:{delay*0.08}s;'
        f'background:linear-gradient(145deg,#232323 0%,#1A1A1A 100%);'
        f'border:1px solid rgba(255,255,255,0.07);border-radius:16px;padding:12px;'
        f'margin-bottom:12px;position:relative;overflow:hidden;'
        f'transition:all 0.3s cubic-bezier(0.4,0,0.2,1);"'
        f' onmouseover="{esc_open}" onmouseout="{esc_close}">'
        # Poster Image
        f'{poster_html}'
        # Rank watermark
        f'<div style="position:absolute;top:280px;right:16px;font-size:3rem;font-weight:900;'
        f'color:rgba(229,9,20,0.08);line-height:1;user-select:none;pointer-events:none;">{rank:02d}</div>'
        # Title row
        f'<div style="display:flex;align-items:flex-start;gap:8px;margin-bottom:8px;">'
        f'<span style="background:#E50914;color:#fff;min-width:22px;height:22px;border-radius:6px;'
        f'display:flex;align-items:center;justify-content:center;font-size:0.68rem;'
        f'font-weight:800;flex-shrink:0;">#{rank}</span>'
        f'<h3 style="color:#FFFFFF;font-size:0.88rem;font-weight:700;line-height:1.2;margin:0;">{name}</h3></div>'
        # Genre badges
        f'<div style="margin-bottom:8px;">{genre_badge(genre)}</div>'
        # Rating row
        f'<div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">'
        f'{star_html(pred)}'
        f'<span style="background:{rc}22;color:{rc};border:1px solid {rc}55;'
        f'padding:1px 8px;border-radius:20px;font-size:0.68rem;font-weight:700;">{pred}/5</span></div>'
        f'{sc_html}</div>'
    )

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    # Branding
    st.markdown(
        '<div style="text-align:center;padding:1.5rem 0 1rem;">'
        '<div style="display:inline-flex;align-items:center;gap:10px;'
        'background:linear-gradient(135deg,#E50914,#B20710);'
        'padding:10px 20px;border-radius:12px;'
        'box-shadow:0 4px 20px rgba(229,9,20,0.4);">'
        '<span style="font-size:1.5rem;">🎬</span>'
        '<span style="color:#fff;font-weight:900;font-size:1.1rem;letter-spacing:0.05em;">CineAI</span>'
        '</div>'
        '<p style="color:#6B6B6B;font-size:0.72rem;margin-top:8px;letter-spacing:0.1em;">'
        'PREMIUM RECOMMENDATION ENGINE</p></div>',
        unsafe_allow_html=True
    )
    st.markdown('<hr style="border-color:rgba(255,255,255,0.08);margin:0 0 1rem;">', unsafe_allow_html=True)

    # Navigation
    st.markdown(
        '<p style="color:#6B6B6B;font-size:0.7rem;font-weight:700;'
        'letter-spacing:0.15em;margin-bottom:8px;">NAVIGATION</p>',
        unsafe_allow_html=True
    )
    for icon, page in [("🏠", "Home"), ("🔍", "Recommendations"), ("📊", "Dashboard"), ("ℹ️", "About")]:
        if st.button(f"{icon}  {page}", key=f"nav_{page}", use_container_width=True):
            st.session_state.active_page = page
            st.rerun()

    st.markdown('<hr style="border-color:rgba(255,255,255,0.08);margin:1rem 0;">', unsafe_allow_html=True)

    # Statistics
    st.markdown(
        '<p style="color:#6B6B6B;font-size:0.7rem;font-weight:700;'
        'letter-spacing:0.15em;margin-bottom:8px;">STATISTICS</p>',
        unsafe_allow_html=True
    )
    ca, cb = st.columns(2)
    with ca:
        st.metric("🎬 Movies", f"{len(movies):,}")
    with cb:
        st.metric("⭐ Ratings", f"{len(ratings):,}")
    st.metric("🔮 Mode", st.session_state.rec_type)
    if st.session_state.predicted_rating:
        st.metric("📈 Pred. Rating", f"{st.session_state.predicted_rating} / 5")

    st.markdown('<hr style="border-color:rgba(255,255,255,0.08);margin:1rem 0;">', unsafe_allow_html=True)
    st.markdown(
        '<div style="color:#6B6B6B;font-size:0.72rem;line-height:1.8;padding:0 4px;">'
        '<div>🤖 <b style="color:#B3B3B3;">Engine:</b> KNN + TF-IDF</div>'
        '<div>📐 <b style="color:#B3B3B3;">Dataset:</b> MovieLens</div>'
        '<div>🔗 <b style="color:#B3B3B3;">Version:</b> 2.0 Premium</div></div>',
        unsafe_allow_html=True
    )

# ============================================================
# HERO SECTION (always visible)
# ============================================================
st.markdown(
    '<div class="fade-in" style="'
    'background:linear-gradient(135deg,#1A0505 0%,#0F0F0F 50%,#05051A 100%);'
    'border-bottom:1px solid rgba(229,9,20,0.2);'
    'padding:3rem 2rem 2.5rem;margin:-1rem -1rem 2rem;'
    'position:relative;overflow:hidden;">'
    # Decorative glow orbs
    '<div style="position:absolute;top:-60px;right:10%;width:300px;height:300px;border-radius:50%;'
    'background:radial-gradient(circle,rgba(229,9,20,0.15) 0%,transparent 70%);pointer-events:none;"></div>'
    '<div style="position:absolute;bottom:-80px;left:5%;width:250px;height:250px;border-radius:50%;'
    'background:radial-gradient(circle,rgba(229,9,20,0.08) 0%,transparent 70%);pointer-events:none;"></div>'
    '<div style="position:relative;z-index:1;max-width:800px;margin:0 auto;text-align:center;">'
    # Live badge
    '<div style="display:inline-flex;align-items:center;gap:8px;'
    'background:rgba(229,9,20,0.12);border:1px solid rgba(229,9,20,0.3);'
    'border-radius:20px;padding:4px 16px;margin-bottom:1.2rem;">'
    '<span style="width:6px;height:6px;background:#E50914;border-radius:50%;'
    'display:inline-block;animation:pulseGlow 2s ease-in-out infinite;"></span>'
    '<span style="color:#E50914;font-size:0.72rem;font-weight:700;letter-spacing:0.15em;">'
    'AI-POWERED RECOMMENDATION ENGINE</span></div>'
    # Title
    '<h1 style="font-size:clamp(2rem,5vw,3.2rem);font-weight:900;color:#FFFFFF;'
    'line-height:1.1;margin:0 0 1rem;letter-spacing:-0.02em;">'
    '🎬 AI Movie '
    '<span style="background:linear-gradient(135deg,#E50914,#FF6B6B);'
    '-webkit-background-clip:text;-webkit-text-fill-color:transparent;'
    'background-clip:text;">Recommendation</span> System</h1>'
    # Subtitle
    '<p style="color:#B3B3B3;font-size:clamp(0.9rem,2vw,1.1rem);font-weight:300;'
    'max-width:520px;margin:0 auto;line-height:1.6;">'
    'Personalized Movie Recommendations powered by AI — '
    '<span style="color:#E50914;font-weight:500;">Content-Based</span>, '
    '<span style="color:#E50914;font-weight:500;">Collaborative</span> &amp; '
    '<span style="color:#E50914;font-weight:500;">Hybrid</span> filtering</p>'
    '</div></div>',
    unsafe_allow_html=True
)

# ============================================================
# PAGE ROUTING
# ============================================================
active_page = st.session_state.active_page

# ------------------------------------------------------------
# HOME / RECOMMENDATIONS PAGE
# ------------------------------------------------------------
if active_page in ("Home", "Recommendations"):

    st.markdown(
        '<div class="fade-in" style="margin-bottom:0.5rem;">'
        '<h2 style="color:#FFFFFF;font-size:1.3rem;font-weight:700;margin-bottom:0.25rem;">'
        '🔍 Find Your Next Favourite</h2>'
        '<p style="color:#6B6B6B;font-size:0.85rem;margin:0;">'
        'Select a movie and recommendation algorithm to discover personalised picks</p></div>',
        unsafe_allow_html=True
    )
    st.markdown('<div style="height:1px;background:rgba(255,255,255,0.06);margin:1rem 0 1.5rem;"></div>', unsafe_allow_html=True)

    # Input row
    ic, tc = st.columns([2, 1], gap="large")
    with ic:
        st.markdown('<p style="color:#B3B3B3;font-size:0.8rem;font-weight:600;letter-spacing:0.08em;margin-bottom:6px;">🎥 SELECT MOVIE</p>', unsafe_allow_html=True)
        movie_list = list(movies["title"].values)
        def_idx = movie_list.index(st.session_state.selected_movie) if st.session_state.selected_movie in movie_list else 0
        selected_movie = st.selectbox("Select Movie", movie_list, index=def_idx,
                                      label_visibility="collapsed", key="movie_sel")
        st.session_state.selected_movie = selected_movie

    with tc:
        st.markdown('<p style="color:#B3B3B3;font-size:0.8rem;font-weight:600;letter-spacing:0.08em;margin-bottom:6px;">🔮 ALGORITHM</p>', unsafe_allow_html=True)
        rec_opts = ["Content Based", "Collaborative Filtering", "Hybrid"]
        recommendation_type = st.selectbox("Recommendation Type", rec_opts,
                                           index=rec_opts.index(st.session_state.rec_type),
                                           label_visibility="collapsed", key="rec_type_sel")
        st.session_state.rec_type = recommendation_type

    # Algorithm pill cards
    pill_data = [
        ("Content Based",           "🎯", "Genre & feature similarity"),
        ("Collaborative Filtering", "👥", "User behaviour patterns"),
        ("Hybrid",                  "⚡", "Best of both worlds"),
    ]
    pcols = st.columns(3, gap="medium")
    for col, (name, icon, desc) in zip(pcols, pill_data):
        sel = recommendation_type == name
        bdr = "2px solid #E50914" if sel else "1px solid rgba(255,255,255,0.08)"
        bg  = "linear-gradient(135deg,rgba(229,9,20,0.15),rgba(229,9,20,0.05))" if sel else "rgba(255,255,255,0.03)"
        gw  = "box-shadow:0 0 20px rgba(229,9,20,0.3);" if sel else ""
        tc2 = "#FFFFFF" if sel else "#B3B3B3"
        dc  = "#E50914" if sel else "#6B6B6B"
        with col:
            st.markdown(
                f'<div style="background:{bg};border:{bdr};border-radius:14px;'
                f'padding:14px 16px;text-align:center;{gw}transition:all 0.3s ease;">'
                f'<div style="font-size:1.4rem;margin-bottom:4px;">{icon}</div>'
                f'<div style="color:{tc2};font-size:0.82rem;font-weight:700;">{name}</div>'
                f'<div style="color:{dc};font-size:0.7rem;margin-top:3px;">{desc}</div></div>',
                unsafe_allow_html=True
            )

    st.markdown('<div style="height:1.5rem;"></div>', unsafe_allow_html=True)

    # CTA Button (centred)
    bl, bc, br = st.columns([1, 1, 1])
    with bc:
        clicked = st.button("🎬  Get Recommendations", use_container_width=True, key="rec_btn")

    # ---- RECOMMENDATION LOGIC (backend unchanged) ----
    if clicked:
        with st.spinner("🔮 Analysing your preferences..."):
            try:
                if recommendation_type == "Content Based":
                    st.session_state.recommendations = list(recommend(selected_movie))
                elif recommendation_type == "Collaborative Filtering":
                    st.session_state.recommendations = [(m, None) for m in collaborative_recommend(1)]
                elif recommendation_type == "Hybrid":
                    st.session_state.recommendations = [(m, None) for m in hybrid_recommend(selected_movie, 1)]
                st.session_state.predicted_rating = predict_movie_rating(selected_movie)
            except Exception as ex:
                st.error(f"Error: {ex}")
                st.session_state.recommendations = None

    # ---- RESULTS DISPLAY ----
    if st.session_state.recommendations is not None:
        recs  = st.session_state.recommendations
        p_rat = st.session_state.predicted_rating or 0

        # Predicted Rating Banner
        rc = "#4CAF50" if p_rat >= 4 else "#FF9800" if p_rat >= 3 else "#E50914"
        st.markdown(
            f'<div class="fade-in" style="background:linear-gradient(135deg,{rc}18,{rc}08);'
            f'border:1px solid {rc}40;border-radius:14px;padding:16px 24px;'
            f'display:flex;align-items:center;gap:16px;margin:1.5rem 0;">'
            f'<div style="font-size:2rem;">⭐</div>'
            f'<div><div style="color:{rc};font-size:0.75rem;font-weight:700;letter-spacing:0.1em;">PREDICTED RATING</div>'
            f'<div style="color:#FFFFFF;font-size:1.4rem;font-weight:800;margin-top:2px;">{p_rat} '
            f'<span style="color:#6B6B6B;font-size:0.9rem;font-weight:400;">/ 5.0</span></div>'
            f'<div style="color:#B3B3B3;font-size:0.78rem;margin-top:2px;">For '
            f'<b style="color:#FFFFFF;">{selected_movie}</b> · {st.session_state.rec_type}</div></div>'
            f'<div style="margin-left:auto;">{star_html(p_rat)}</div></div>',
            unsafe_allow_html=True
        )

        # Section header
        n_shown = min(5, len(recs))
        st.markdown(
            f'<div style="margin:1.5rem 0 1rem;">'
            f'<h2 style="color:#FFFFFF;font-size:1.25rem;font-weight:700;margin:0 0 4px;">🍿 Recommended For You</h2>'
            f'<p style="color:#6B6B6B;font-size:0.82rem;margin:0;">{n_shown} movies · {st.session_state.rec_type}</p></div>',
            unsafe_allow_html=True
        )

        # Movie Cards
        ccols = st.columns(n_shown, gap="medium")
        for i in range(n_shown):
            rec = recs[i]
            movie_name = rec[0] if isinstance(rec, (tuple, list)) else rec
            score      = rec[1] if isinstance(rec, (tuple, list)) and len(rec) == 2 else None
            gm = movies[movies["title"] == movie_name]["genres"].values
            genre = gm[0] if len(gm) > 0 else "Unknown"
            try:
                card_r = predict_movie_rating(movie_name)
            except Exception:
                card_r = p_rat
            poster_url = get_cached_poster(movie_name)
            with ccols[i]:
                st.markdown(movie_card(i + 1, movie_name, genre, card_r, score, poster_url, i), unsafe_allow_html=True)

# ------------------------------------------------------------
# DASHBOARD PAGE
# ------------------------------------------------------------
elif active_page == "Dashboard":
    st.markdown(
        '<div class="fade-in" style="margin-bottom:1.5rem;">'
        '<h2 style="color:#FFFFFF;font-size:1.3rem;font-weight:700;margin:0 0 4px;">📊 Analytics Dashboard</h2>'
        '<p style="color:#6B6B6B;font-size:0.85rem;">Explore dataset statistics and recommendation analytics</p></div>',
        unsafe_allow_html=True
    )

    PLY = dict(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter,sans-serif", color="#B3B3B3", size=12),
        title_font=dict(family="Inter,sans-serif", color="#FFFFFF", size=15),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#B3B3B3")),
        margin=dict(l=16, r=16, t=48, b=16),
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.06)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.06)", zerolinecolor="rgba(255,255,255,0.06)"),
    )

    g_ser = (movies["genres"].str.replace("(no genres listed)", "", regex=False)
             .str.split("|").explode().str.strip())
    gc = g_ser[g_ser != ""].value_counts().reset_index()
    gc.columns = ["Genre", "Count"]
    colors = [GENRE_COLORS.get(g, "#888") for g in gc["Genre"]]

    # Row 1
    c1, c2 = st.columns(2, gap="large")
    _card_wrap = '<div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.08);border-radius:16px;padding:16px;">'
    with c1:
        st.markdown(_card_wrap, unsafe_allow_html=True)
        fig = go.Figure(go.Pie(
            labels=gc["Genre"], values=gc["Count"], hole=0.55,
            marker_colors=colors, textinfo="label+percent",
            textfont=dict(size=10, color="#FFFFFF"),
            hovertemplate="<b>%{label}</b><br>Movies: %{value}<br>%{percent}<extra></extra>",
        ))
        fig.update_layout(**PLY, title="🎭 Genre Distribution", showlegend=False,
            annotations=[dict(text=f"<b>{len(movies):,}</b><br>Movies",
                x=0.5, y=0.5, font_size=16, showarrow=False, font_color="#FFFFFF")])
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c2:
        st.markdown(_card_wrap, unsafe_allow_html=True)
        t15 = gc.head(15)
        fig = go.Figure(go.Bar(
            x=t15["Genre"], y=t15["Count"],
            marker_color=[GENRE_COLORS.get(g, "#E50914") for g in t15["Genre"]],
            hovertemplate="<b>%{x}</b><br>Movies: %{y}<extra></extra>",
        ))
        fig.update_layout(**PLY, title="📊 Top Genres by Movie Count", xaxis_tickangle=-35)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Row 2
    c3, c4 = st.columns(2, gap="large")
    with c3:
        st.markdown(_card_wrap, unsafe_allow_html=True)
        fig = go.Figure(go.Histogram(
            x=ratings["rating"], nbinsx=18,
            marker_color="#E50914", marker_line_color="rgba(0,0,0,0.3)",
            marker_line_width=1, opacity=0.85,
            hovertemplate="Rating: %{x}<br>Count: %{y}<extra></extra>",
        ))
        fig.update_layout(**PLY, title="⭐ Rating Distribution",
                          xaxis_title="Rating (0.5 - 5.0)", yaxis_title="Count")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c4:
        st.markdown(_card_wrap, unsafe_allow_html=True)
        t10 = gc.head(10)
        fig = go.Figure(go.Bar(
            y=t10["Genre"][::-1], x=t10["Count"][::-1], orientation="h",
            marker_color=[GENRE_COLORS.get(g, "#E50914") for g in t10["Genre"][::-1]],
            hovertemplate="<b>%{y}</b><br>Movies: %{x}<extra></extra>",
        ))
        fig.update_layout(**PLY, title="🏆 Top 10 Genres Ranking")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Stats row
    st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)
    s1, s2, s3, s4 = st.columns(4, gap="medium")
    avg_r = round(ratings["rating"].mean(), 2)
    ucnt  = ratings["userId"].nunique()
    topg  = gc.iloc[0]["Genre"]
    gtot  = gc[gc["Count"] > 0].shape[0]
    for col, lbl, val, ico in [
        (s1, "Average Rating", f"{avg_r} \u2605", "📊"),
        (s2, "Unique Users", f"{ucnt:,}", "👥"),
        (s3, "Top Genre", topg, "🏆"),
        (s4, "Total Genres", str(gtot), "🎭"),
    ]:
        with col:
            st.markdown(
                f'<div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.08);'
                f'border-radius:14px;padding:18px;text-align:center;transition:all 0.3s;"'
                f' onmouseover="this.style.borderColor=\'rgba(229,9,20,0.4)\'"'
                f' onmouseout="this.style.borderColor=\'rgba(255,255,255,0.08)\'">'
                f'<div style="font-size:1.5rem;margin-bottom:6px;">{ico}</div>'
                f'<div style="color:#E50914;font-size:0.7rem;font-weight:700;letter-spacing:0.1em;margin-bottom:4px;">{lbl.upper()}</div>'
                f'<div style="color:#FFFFFF;font-size:1.2rem;font-weight:800;">{val}</div></div>',
                unsafe_allow_html=True
            )

# ------------------------------------------------------------
# ABOUT PAGE
# ------------------------------------------------------------
elif active_page == "About":
    st.markdown(
        '<div class="fade-in" style="max-width:760px;margin:0 auto;">'
        '<div style="text-align:center;margin-bottom:2.5rem;">'
        '<div style="font-size:3rem;margin-bottom:0.5rem;">🎬</div>'
        '<h1 style="color:#FFFFFF;font-size:1.8rem;font-weight:900;margin:0 0 0.5rem;">'
        'CineAI — AI Movie Recommendation System</h1>'
        '<p style="color:#B3B3B3;font-size:0.95rem;">A production-quality AI recommendation engine '
        'built for portfolio &amp; academic demonstration</p>'
        '<div style="display:inline-block;background:rgba(229,9,20,0.12);'
        'border:1px solid rgba(229,9,20,0.3);border-radius:20px;padding:4px 16px;margin-top:12px;">'
        '<span style="color:#E50914;font-size:0.75rem;font-weight:700;letter-spacing:0.1em;">'
        '\u2726 VERSION 2.0 PREMIUM</span></div></div>'
        '<h2 style="color:#FFFFFF;font-size:1.1rem;font-weight:700;margin:0 0 1rem;">🤖 Recommendation Algorithms</h2>'
        '<div style="display:grid;gap:12px;margin-bottom:2rem;">'
        # Algorithm 1
        '<div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.08);'
        'border-left:4px solid #4CAF50;border-radius:12px;padding:18px;">'
        '<div style="color:#4CAF50;font-size:0.75rem;font-weight:700;letter-spacing:0.1em;margin-bottom:6px;">'
        'ALGORITHM 01 · CONTENT-BASED FILTERING</div>'
        '<div style="color:#FFFFFF;font-weight:600;margin-bottom:4px;">TF-IDF + Cosine Similarity</div>'
        '<div style="color:#B3B3B3;font-size:0.85rem;line-height:1.6;">'
        'Converts movie genres into TF-IDF feature vectors and computes cosine similarity scores '
        'to recommend films sharing the same thematic characteristics as the selected title.</div></div>'
        # Algorithm 2
        '<div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.08);'
        'border-left:4px solid #2196F3;border-radius:12px;padding:18px;">'
        '<div style="color:#2196F3;font-size:0.75rem;font-weight:700;letter-spacing:0.1em;margin-bottom:6px;">'
        'ALGORITHM 02 · COLLABORATIVE FILTERING</div>'
        '<div style="color:#FFFFFF;font-weight:600;margin-bottom:4px;">KNN-Based (Surprise Library)</div>'
        '<div style="color:#B3B3B3;font-size:0.85rem;line-height:1.6;">'
        'Leverages K-Nearest Neighbours on the MovieLens ratings matrix to identify users '
        'with similar taste and surface movies highly rated by those neighbours.</div></div>'
        # Algorithm 3
        '<div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.08);'
        'border-left:4px solid #E50914;border-radius:12px;padding:18px;">'
        '<div style="color:#E50914;font-size:0.75rem;font-weight:700;letter-spacing:0.1em;margin-bottom:6px;">'
        'ALGORITHM 03 · HYBRID RECOMMENDATION</div>'
        '<div style="color:#FFFFFF;font-weight:600;margin-bottom:4px;">Content + Collaborative Fusion</div>'
        '<div style="color:#B3B3B3;font-size:0.85rem;line-height:1.6;">'
        'Merges results from both Content-Based and Collaborative Filtering, de-duplicating '
        'and returning the best 10 personalised recommendations for a complete experience.</div></div>'
        '</div></div>',
        unsafe_allow_html=True
    )

    # Tech stack
    st.markdown('<h2 style="color:#FFFFFF;font-size:1.1rem;font-weight:700;margin:0 0 1rem;'
                'max-width:760px;margin-left:auto;margin-right:auto;">🛠️ Technology Stack</h2>',
                unsafe_allow_html=True)
    tech = [
        ("🐍","Python 3","Core Language"), ("🎈","Streamlit","Web Framework"),
        ("🔢","scikit-learn","ML / TF-IDF"), ("🤝","Surprise","Collaborative KNN"),
        ("📊","Plotly","Data Visualisation"), ("🐼","Pandas","Data Processing"),
    ]
    tcols = st.columns(3, gap="small")
    for i, (ico, nm, role) in enumerate(tech):
        with tcols[i % 3]:
            st.markdown(
                f'<div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.08);'
                f'border-radius:12px;padding:14px;text-align:center;margin-bottom:10px;">'
                f'<div style="font-size:1.4rem;">{ico}</div>'
                f'<div style="color:#FFFFFF;font-size:0.85rem;font-weight:700;margin:4px 0 2px;">{nm}</div>'
                f'<div style="color:#6B6B6B;font-size:0.72rem;">{role}</div></div>',
                unsafe_allow_html=True
            )

    st.markdown(
        '<div style="max-width:760px;margin:1rem auto 0;">'
        '<h2 style="color:#FFFFFF;font-size:1.1rem;font-weight:700;margin:0 0 1rem;">📂 Dataset</h2>'
        '<div style="background:rgba(255,255,255,0.03);border:1px solid rgba(255,255,255,0.08);'
        'border-radius:12px;padding:18px;">'
        '<div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">'
        '<span style="font-size:1.5rem;">🎬</span>'
        '<div><div style="color:#FFFFFF;font-weight:700;">MovieLens Dataset</div>'
        '<div style="color:#B3B3B3;font-size:0.82rem;">9,742 movies · 100,836 ratings · 610 users · 20 genres</div></div>'
        '<div style="margin-left:auto;"><span style="background:rgba(229,9,20,0.12);color:#E50914;'
        'border:1px solid rgba(229,9,20,0.3);padding:4px 12px;border-radius:20px;'
        'font-size:0.72rem;font-weight:700;">Open Source</span></div>'
        '</div></div></div>',
        unsafe_allow_html=True
    )

# ============================================================
# FOOTER
# ============================================================
st.markdown(
    '<div style="border-top:1px solid rgba(255,255,255,0.06);margin-top:3rem;'
    'padding:1.5rem 0;text-align:center;color:#3D3D3D;font-size:0.78rem;">'
    'Made with <span style="color:#E50914;">\u2665</span> \u00b7 '
    '<span style="color:#555;">CineAI v2.0</span> \u00b7 '
    'AI Movie Recommendation System \u00b7 '
    '<span style="color:#555;">Powered by MovieLens</span></div>',
    unsafe_allow_html=True
)