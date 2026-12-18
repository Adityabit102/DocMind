"use client";

/**
 * Circle-expand button: a solid disc grows from the corner to fill the pill on
 * hover, and the label flips to the paper colour. Flat fills only.
 *
 * Pass `href` to render it as a link (a real <a>, so it is never a button
 * nested inside a link); otherwise it is a <button>.
 */
import Link from "next/link";
import { motion } from "framer-motion";

const MotionLink = motion(Link);

export function CircleExpandButton({
  children,
  onClick,
  href,
  type = "button",
  className = "",
}: {
  children: React.ReactNode;
  onClick?: () => void;
  href?: string;
  type?: "button" | "submit";
  className?: string;
}) {
  const shared = {
    initial: "rest",
    whileHover: "hover",
    whileTap: { scale: 0.97 },
    animate: "rest",
    className: `relative isolate inline-flex items-center overflow-hidden rounded-full border border-ink-900 px-7 py-3 font-medium ${className}`,
  } as const;
  const inner = (
    <>
      <motion.span
        aria-hidden
        className="absolute left-4 top-1/2 -z-10 h-4 w-4 -translate-y-1/2 rounded-full bg-ink-900"
        variants={{ rest: { scale: 1 }, hover: { scale: 22 } }}
        transition={{ type: "spring", stiffness: 220, damping: 28 }}
      />
      <motion.span
        className="relative z-10"
        variants={{ rest: { color: "#4a4031" }, hover: { color: "#f7f1e9" } }}
      >
        {children}
      </motion.span>
    </>
  );
  if (href) {
    return (
      <MotionLink href={href} {...shared}>
        {inner}
      </MotionLink>
    );
  }
  return (
    <motion.button type={type} onClick={onClick} {...shared}>
      {inner}
    </motion.button>
  );
}
