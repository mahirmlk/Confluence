import Image from "next/image";
import styles from "./Footer.module.css";

export function Footer() {
  return (
    <footer className={styles.footer}>
      <div className={styles.poster}>
        <Image
          src="/footer-olive-field.png"
          alt="Outlast your excuses. A person seated at a computer in a vast olive field."
          width={1672}
          height={941}
          sizes="100vw"
        />
        <p className={styles.credit}>
          built by <a href="https://www.mahirmalik.in/" target="_blank" rel="noopener noreferrer">Mahir Malik</a>
        </p>
      </div>
    </footer>
  );
}
