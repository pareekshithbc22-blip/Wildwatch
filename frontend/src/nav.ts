import { Activity, AudioWaveform, BookOpenCheck, GitBranch, Network, ScanSearch, Settings, type LucideIcon } from 'lucide-react'

export interface NavItem { to: string; label: string; hint: string; icon: LucideIcon }

export const NAV: NavItem[] = [
  { to: '/identify', label: 'Identify', hint: 'Image, audio, video or paired', icon: ScanSearch },
  { to: '/discovery', label: 'Discovery Map', hint: 'Satellite map of India and embedding space', icon: Network },
  { to: '/taxonomy', label: 'Taxonomy & Lineage', hint: 'Class, order, family, genus, species', icon: GitBranch },
  { to: '/species', label: 'Species Atlas', hint: 'Catalogue with photographs', icon: BookOpenCheck },
  { to: '/spectrogram', label: 'Spectrogram', hint: '3D spectrograms of past detections', icon: AudioWaveform },
  { to: '/ghost-population', label: 'Ghost Population', hint: 'Bias correction & verification sites', icon: Activity },
]

export const SETTINGS: NavItem = { to: '/settings', label: 'Settings', hint: 'Thresholds and model status', icon: Settings }