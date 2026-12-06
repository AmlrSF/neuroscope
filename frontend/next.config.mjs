// The browser calls /api/* on this app; Next forwards it to FastAPI (which serves everything under /api).
// Works with no .env.local. To point elsewhere, set API_URL in .env.local and restart `npm run dev`.
const API = process.env.API_URL || "http://127.0.0.1:8000/api";
export default {
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API}/:path*` }];
  },
};
