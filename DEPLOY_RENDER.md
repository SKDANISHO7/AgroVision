# Public demo deployment

The `render.yaml` Blueprint starts the existing FastAPI app and serves its UI
and API from the same public URL. It uses the free web-service plan for a
low-cost demonstration.

## Deploy

1. Push the project branch containing `render.yaml` to GitHub.
2. Sign in at [Render](https://dashboard.render.com/) and choose **New → Blueprint**.
3. Connect `SKDANISHO7/AgroVision`, select the deployment branch, and apply the
   Blueprint. Render will build the Python dependencies and start `python run.py`.
4. Wait for `/api/health` to pass. Render will show the public `onrender.com`
   URL for the service.

## Demo limits

- Free web services sleep after inactivity and can take about a minute to wake.
- The free service has ephemeral storage. Its SQLite weather history/cache and
  uploaded files are not durable across service replacement or restart.
- Automatic national background weather refresh is disabled in the demo
  configuration to avoid bulk API traffic. The on-demand live weather endpoints
  remain available when the host has outbound internet access.
- The large PyTorch disease dependencies are optional and are not installed by
  this free-tier build. `/api/health` reports the actual disease-model state;
  image diagnosis may therefore be unavailable on the hosted demo even though
  the rest of the app is online.
- Open-Meteo's public endpoint has non-commercial terms. Commercial use needs
  the provider's paid plan and configured credentials.

For durable weather history or the full image model, move to a paid host with
persistent storage and enough memory, then configure the weather license and
install `requirements-disease.txt`.
