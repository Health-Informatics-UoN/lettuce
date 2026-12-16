import nextra from 'nextra'

/** @type {import('next').NextConfig} */
const nextConfig = {
  basePath: '/lettuce',
  assetPrefix: '/lettuce',
  output: 'export',
  images: {
    unoptimized: true // mandatory, otherwise won't export
  }
}

const withNextra = nextra({
  latex: true
})

export default withNextra(nextConfig)
