import { motion } from "framer-motion";

const TITLE_WORDS = [
  "XAI",
  "Student",
  "Academic",
  "Placement",
  "Predictor",
];

export default function Header() {
  return (
    <header className="hero-heading">
      <motion.h1
        initial="hidden"
        animate="visible"
        variants={{
          hidden: {},
          visible: {
            transition: { staggerChildren: 0.08, delayChildren: 0.05 },
          },
        }}
      >
        {TITLE_WORDS.map((word, i) => (
          <motion.span
            key={word}
            className={i === 0 ? "title-word accent-word" : "title-word"}
            variants={{
              hidden: { opacity: 0, y: 18, filter: "blur(6px)" },
              visible: {
                opacity: 1,
                y: 0,
                filter: "blur(0px)",
                transition: { duration: 0.55, ease: [0.22, 1, 0.36, 1] },
              },
            }}
          >
            {word}
          </motion.span>
        ))}
      </motion.h1>
    </header>
  );
}