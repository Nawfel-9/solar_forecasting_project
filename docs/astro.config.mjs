import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

export default defineConfig({
  site: 'https://nawfel-9.github.io',
  base: '/solar_forecasting_project',
  trailingSlash: 'always',
  integrations: [
    starlight({
      title: 'SolarPower Forecast',
      description: 'Forecasting solar generation and electricity demand to estimate the savings of a solar plant.',
      logo: { src: './src/assets/mark.svg', alt: '' },
      locales: {
        root: { label: 'English', lang: 'en' },
        fr: { label: 'Français', lang: 'fr' },
      },
      favicon: '/favicon.svg',
      social: [{ icon: 'github', label: 'Source code', href: 'https://github.com/Nawfel-9/solar_forecasting_project' }],
      customCss: [
        '@fontsource-variable/stix-two-text/wght.css',
        '@fontsource-variable/stix-two-text/wght-italic.css',
        '@fontsource-variable/ibm-plex-sans/wght.css',
        '@fontsource/ibm-plex-mono/400.css',
        'katex/dist/katex.min.css',
        './src/styles/report.css',
      ],
      sidebar: [
        {
          label: 'Report', translations: { fr: 'Rapport' },
          items: [
            { label: 'Summary', translations: { fr: 'Résumé' }, slug: 'index' },
            { label: '1  Introduction', translations: { fr: '1  Introduction' }, slug: 'report/introduction' },
            { label: '2  Data', translations: { fr: '2  Données' }, slug: 'report/data' },
            { label: '3  Forecasting models', translations: { fr: '3  Modèles de prévision' }, slug: 'report/models' },
            { label: '4  From forecast to savings', translations: { fr: '4  De la prévision aux économies' }, slug: 'report/savings' },
            { label: '5  Results', translations: { fr: '5  Résultats' }, slug: 'report/results' },
            { label: '6  Discussion', translations: { fr: '6  Discussion' }, slug: 'report/discussion' },
          ],
        },
        {
          label: 'Using the project', translations: { fr: 'Utiliser le projet' },
          items: [
            { label: 'Install and run', translations: { fr: 'Installer et lancer' }, slug: 'guide/install' },
            { label: 'Rebuild and retrain', translations: { fr: 'Reconstruire et réentraîner' }, slug: 'guide/retrain' },
            { label: 'Code and configuration', translations: { fr: 'Code et configuration' }, slug: 'guide/code' },
          ],
        },
      ],
    }),
  ],
});
