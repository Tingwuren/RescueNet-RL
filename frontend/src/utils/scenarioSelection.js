import { formatPlainDisasterName } from './scenarioLabels';

const typeKeys = { '暴雨': 'rainstorm', '台风': 'typhoon', '地震': 'earthquake', '洪水': 'flood', '泥石流': 'debris_flow' };
const typeOrder = ['rainstorm', 'typhoon', 'earthquake', 'flood', 'debris_flow'];
export const severityLabels = { level_1: '一般', level_2: '中等', level_3: '严重', level_4: '特别严重' };
export const scenarioGroupKey = scenario => typeKeys[formatPlainDisasterName(scenario?.disaster_type, scenario?.source_scenario, scenario?.name)] || scenario?.disaster_type || '';
export const scenarioGradeKey = scenario => scenario?.severity_level || String(scenario?.name || '').split('__')[1] || 'level_4';

export const scenariosForGroup = (scenarios, key) => {
  const grades = new Map();
  const primaryNames = {
    typhoon: 'typhoon_residual', flood: 'flood_no_residual',
    earthquake: 'earthquake_residual', rainstorm: 'rainstorm_urban_waterlogging',
    debris_flow: 'debris_flow_mountain',
  };
  const isPrimary = scenario => scenario.name === primaryNames[key]
    || scenario.name.startsWith(`${primaryNames[key]}__`);
  for (const scenario of scenarios.filter(item => scenarioGroupKey(item) === key)) {
    const grade = scenarioGradeKey(scenario);
    const current = grades.get(grade);
    // Resolve duplicate disaster/grade entries consistently on all three pages.
    // The primary scenarios carry the published user counts and network conditions;
    // imported datasets remain available through their existing import controls.
    if (!current || (isPrimary(scenario) && !isPrimary(current))
      || (isPrimary(scenario) === isPrimary(current) && !current.severity_level && scenario.severity_level)) {
      grades.set(grade, scenario);
    }
  }
  return [...grades.values()].sort((a,b) => scenarioGradeKey(a).localeCompare(scenarioGradeKey(b)));
};

export const disasterOptions = scenarios => typeOrder
  .filter(key => scenarios.some(item => scenarioGroupKey(item) === key))
  .map(key => ({ key, label: Object.keys(typeKeys).find(label => typeKeys[label] === key), description: `${scenariosForGroup(scenarios,key).length} 个受灾等级` }));

export const preferredScenario = (scenarios, key, grade = 'level_4') => {
  const candidates = scenariosForGroup(scenarios,key);
  return candidates.find(item => scenarioGradeKey(item) === grade) || candidates.at(-1) || null;
};
