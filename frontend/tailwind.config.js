/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        canvas: "#F7F6F2",
        surface: "#FFFFFF",
        navy: "#0F172A",
        slateMuted: "#52525B",
        tealAccent: "#0D6E6E",
        softTeal: "#EBF5F4",
        warmSand: "#FBF6EE",
        warnAmber: "#B45309",
        criticalRed: "#B91C1C",
        borderSubtle: "#E7E5E4",
      },
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "sans-serif"],
        display: ["Plus Jakarta Sans", "Inter", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "ui-monospace", "SFMono-Regular", "monospace"],
      },
      boxShadow: {
        card: "0 1px 3px rgba(15, 23, 42, 0.04), 0 1px 2px rgba(15, 23, 42, 0.02)",
      },
    },
  },
  plugins: [],
};
