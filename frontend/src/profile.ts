import { useEffect, useState } from 'react'
import { api, type NormResponse, type Profile } from './api'

export interface UserProfile extends Profile {
  name: string
  exclude: string[]
}

export const EMPTY_PROFILE: UserProfile = {
  name: '', sex: 'female', age: 25, weight_kg: 60, height_cm: 168, activity: 'light', goal: 'keep', exclude: [],
}

export function useNorm(profile: UserProfile | null) {
  const [norm, setNorm] = useState<NormResponse | null>(null)
  const key = profile && JSON.stringify([profile.sex, profile.age, profile.weight_kg, profile.height_cm, profile.activity, profile.goal])
  useEffect(() => {
    if (!profile) return
    api.norm(profile).then(setNorm).catch(() => setNorm(null))
  }, [key]) // eslint-disable-line react-hooks/exhaustive-deps
  return profile ? norm : null
}

