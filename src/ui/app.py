import os

import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
REQUEST_TIMEOUT = 30

st.set_page_config(
    page_title="Bank Marketing Prediction",
    page_icon="🏦",
    layout="wide",
)

st.title("Прогнозирование подписки на банковский депозит")

# Получение информации о состоянии API и версии модели.
try:
    health_response = requests.get(
        f"{API_BASE_URL}/health",
        timeout=REQUEST_TIMEOUT,
    )
    health_response.raise_for_status()
    health = health_response.json()

    if health.get("status") == "ok" and health.get("model_loaded"):
        st.success(f"API доступно. Версия модели: {health['model_version']}")
    else:
        st.warning("API доступно, но модель не загружена.")
except requests.RequestException as error:
    st.error(f"Не удалось подключиться к API: {error}")
    st.info("Убедитесь, что FastAPI запущен и доступен по адресу " + API_BASE_URL)

st.divider()

st.subheader("Данные клиента")

with st.form("prediction_form"):
    left, right = st.columns(2)

    with left:
        st.markdown("#### Числовые признаки")

        age = st.number_input("Возраст", min_value=17, max_value=100, value=35)
        campaign = st.number_input(
            "Количество контактов в текущей кампании",
            min_value=1,
            value=1,
        )
        previous = st.number_input(
            "Количество контактов до текущей кампании",
            min_value=0,
            value=0,
        )
        pdays = st.number_input(
            "Количество дней с предыдущего контакта (999 — контакта ранее не было)",
            min_value=0,
            max_value=999,
            value=999,
        )
        emp_var_rate = st.number_input(
            "Изменение уровня занятости",
            value=1.1,
            format="%.3f",
        )
        cons_price_idx = st.number_input(
            "Индекс потребительских цен",
            value=93.994,
            format="%.3f",
        )
        cons_conf_idx = st.number_input(
            "Индекс потребительской уверенности",
            value=-36.4,
            format="%.3f",
        )
        euribor3m = st.number_input(
            "Ставка Euribor за 3 месяца",
            value=4.857,
            format="%.3f",
        )
        nr_employed = st.number_input(
            "Количество занятых",
            value=5191.0,
            format="%.3f",
        )

    with right:
        st.markdown("#### Категориальные признаки")

        job = st.selectbox(
            "Профессия",
            [
                "admin.",
                "blue-collar",
                "entrepreneur",
                "housemaid",
                "management",
                "retired",
                "self-employed",
                "services",
                "student",
                "technician",
                "unemployed",
                "unknown",
            ],
        )
        marital = st.selectbox(
            "Семейное положение",
            ["divorced", "married", "single", "unknown"],
        )
        education = st.selectbox(
            "Образование",
            [
                "basic.4y",
                "basic.6y",
                "basic.9y",
                "high.school",
                "illiterate",
                "professional.course",
                "university.degree",
                "unknown",
            ],
        )
        default = st.selectbox("Кредит в просрочке", ["no", "unknown", "yes"])
        housing = st.selectbox("Жилищный кредит", ["no", "unknown", "yes"])
        loan = st.selectbox("Потребительский кредит", ["no", "unknown", "yes"])
        contact = st.selectbox("Тип контакта", ["cellular", "telephone"])
        month = st.selectbox(
            "Месяц последнего контакта",
            ["apr", "aug", "dec", "jul", "jun", "mar", "may", "nov", "oct", "sep"],
        )
        day_of_week = st.selectbox(
            "День недели",
            ["fri", "mon", "thu", "tue", "wed"],
        )
        poutcome = st.selectbox(
            "Результат предыдущей кампании",
            ["failure", "nonexistent", "success"],
        )

    submitted = st.form_submit_button(
        "Получить прогноз",
        use_container_width=True,
    )

if submitted:
    payload = {
        "age": age,
        "campaign": campaign,
        "previous": previous,
        "emp.var.rate": emp_var_rate,
        "cons.price.idx": cons_price_idx,
        "cons.conf.idx": cons_conf_idx,
        "euribor3m": euribor3m,
        "nr.employed": nr_employed,
        "pdays": pdays,
        "previously_contacted": int(pdays != 999),
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "month": month,
        "day_of_week": day_of_week,
        "poutcome": poutcome,
    }

    try:
        with st.spinner("Получаем прогноз от модели..."):
            response = requests.post(
                f"{API_BASE_URL}/predict",
                json=payload,
                timeout=REQUEST_TIMEOUT,
            )
            response.raise_for_status()
            result = response.json()

        st.subheader("Результат прогнозирования")

        if result["prediction"] == 1:
            st.success("Подписка на срочный депозит будет")
        else:
            st.info("Подписки на срочный депозит не будет")

        st.metric(
            "Вероятность подписки",
            f"{result['probability']:.2%}",
        )
        st.metric(
            "Порог классификации",
            f"{result['threshold']:.2f}",
        )
        st.caption(f"Версия модели: {result['model_version']}")

    except requests.HTTPError as error:
        try:
            detail = response.json().get("detail", str(error))
        except ValueError:
            detail = response.text

        st.error(f"Ошибка API ({response.status_code}): {detail}")

    except requests.RequestException as error:
        st.error(f"Ошибка соединения с API: {error}")

    except (KeyError, ValueError) as error:
        st.error(f"Не удалось обработать ответ API: {error}")
