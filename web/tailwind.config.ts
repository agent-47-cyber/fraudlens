import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "#0B0E14",
        panel: "#121721",
        elev: "#1A2232",
        line: "#253045",
        ink: "#E6ECF5",
        muted: "#8D9AB0",
        accent: "#3B82F6",
        fraud: "#EF4444",
      },
    },
  },
  plugins: [],
};

export default config;
