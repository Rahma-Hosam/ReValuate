# ReValuate

**ReValuate** is a digital thrift marketplace that helps sellers evaluate and price second-hand clothing. It combines machine-learning predictions with a frontend for product evaluation and resale.

## Frontend

This React application is built with Vite.

```bash
npm install
npm run dev
```

Set `VITE_API_BASE_URL` in your local `.env` file to the HTTPS URL of the API before connecting to a backend. The `.env` file is ignored by Git. Development-only mock authentication and demo data can be enabled with `VITE_ENABLE_DEV_AUTH_MOCK=true` and `VITE_ENABLE_DEMO_DATA=true`.

Run the frontend checks with:

```bash
npm run build
npm run lint
```

## Machine-learning architecture

The core engine uses a dual-prediction machine-learning pipeline trained on second-hand garment attributes such as material composition, brand value, wear, and pilling.

### Circular-economy pathway classifier

Evaluates a garment's condition and routes it to an appropriate circular-economy pathway, such as **Reuse**, **Export**, or **Recycle**.

### Resale price estimator

Estimates a resale price range for garments eligible for resale, based on their predicted pathway, brand value, fabric quality, and condition. Items routed strictly for recycling default to **$0**.

## Team

* **Rahma Hosam** – Machine Learning
* **Rahma AbdElaleem** – UI/UX
* **Engi Alaa** – Backend
* **Rahma AbdElraheem** – Frontend
