import { Footer, Layout, Navbar } from 'nextra-theme-docs'
import { Head } from 'nextra/components'
import { getPageMap } from 'nextra/page-map'
import 'nextra-theme-docs/style.css'

export const metadata = {
  title: {
    default: 'Lettuce documentation',
    template: '%s – Lettuce documentation'
  }
}

const navbar = (
  <Navbar
    logo={<span>Lettuce documentation</span>}
    projectLink="https://github.com/health-informatics-uon/lettuce"
  />
)

const footer = (
  <Footer>
    <span>
      © {new Date().getFullYear()}{' '}
      <a href="https://nottingham.ac.uk" target="_blank">
        <img
          src="/lettuce/uon_white_text_web.png"
          alt="University of Nottingham"
          width={243}
          height={90}
        />
      </a>
      <br />
      MIT licence
    </span>
  </Footer>
)

export default async function RootLayout({ children }) {
  return (
    <html lang="en" dir="ltr" suppressHydrationWarning>
      <Head />
      <body>
        <Layout
          navbar={navbar}
          footer={footer}
          pageMap={await getPageMap()}
          docsRepositoryBase="https://github.com/health-informatics-uon/lettuce/tree/main/website"
        >
          {children}
        </Layout>
      </body>
    </html>
  )
}
