import type { Config } from "tailwindcss";

export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        surface: "#0d1117",
        panel: "#111827",
        line: "rgba(148, 163, 184, 0.18)"
      },
      boxShadow: {
        soft: "0 24px 80px rgba(0, 0, 0, 0.32)"
      }
    }
  },
  plugins: []
} satisfies Config;
