# Kailey Nobles
# Capstone Project: Predicting EMS Unit Response Time in San Francisco

####################################################################################################################################################
############## Data Collection, Cleaning, and Preprocessing ########################################################################################
####################################################################################################################################################

library(dplyr)
library(tidyr)
library(readr)
library(corrplot)
library(RColorBrewer)
library(ggplot2)
library(ggformula)
library(caret)
library(xgboost)
library(randomForest)
library(ranger)
library(DiagrammeR)
library(corrplot)
library(lubridate)
library(sf)
library(car)
library(Matrix)
library(geosphere)
library(vip)
library(SHAPforxgboost)
library(pdp)

# Read in the response time data
ems_data <- read_csv("ems_data.csv")
head(ems_data)

############## Data Exploration #############
str(ems_data)
summary(ems_data)
head(ems_data)
dim(ems_data)
glimpse(ems_data)

# Confirm that the data range is what we would expect, 2020-2026
range(ems_data$`Call Date`)

############## Initial Transformations ############
# Filter out cancelled calls
ems_data <- ems_data %>% filter(`Call Final Disposition` != "Cancelled")

# There can be multiple calls and responses to a single incident
# We are only looking at the first response to each incident, not the average of all
# So filter to the first response of each Incident Number
ems_first_response <- ems_data %>%
  group_by(`Incident Number`) %>%
  slice_min(`On Scene DtTm`, n=1, with_ties=FALSE) %>%
  ungroup()

############## Missing Data #############
# Count column NAs
ems_data_blanks <- ems_first_response %>% 
  summarise(across(everything(), ~sum(is.na(.))))
print(ems_data_blanks)

# Check % of data missing data
colSums(is.na(ems_first_response)) / nrow(ems_first_response)

# Filter out rows where On Scene DtTm is NA
ems_first_response <- ems_first_response %>% drop_na(`On Scene DtTm`)
dim(ems_first_response) # Drops 233k rows

# Remove the rows where the column has small amount of NAs
ems_first_response <- ems_first_response[!is.na(ems_first_response$`Original Priority`), ]
ems_first_response <- ems_first_response[!is.na(ems_first_response$`Call Type Group`), ]
ems_first_response <- ems_first_response[!is.na(ems_first_response$`City`), ]
ems_first_response <- ems_first_response[!is.na(ems_first_response$`Zipcode of Incident`), ]
ems_first_response <- ems_first_response[!is.na(ems_first_response$`Address`), ]
ems_first_response <- ems_first_response[!is.na(ems_first_response$`Station Area`), ]


############## Variable Reduction ##############
# Create column indicating it's a patient transport vehicle before we drop the Transport DtTm field
ems_first_response$`Patient Transport Vehicle` <- ifelse(is.na(ems_first_response$`Transport DtTm`), FALSE, TRUE)

# Drop datetime columns that are not relevant to the analysis and come after the response
ems_first_response <- ems_first_response %>% select(-c(`Hospital DtTm`, `Available DtTm`, `Transport DtTm`))

# Drop column with no unique values
ems_first_response %>% distinct(`Number of Alarms`)
ems_first_response <- ems_first_response %>% select(-`Number of Alarms`)

# Drop metadata
ems_first_response <- ems_first_response %>% select(-c(`data_as_of`, `data_loaded_at`))

# Drop columns that provide future info to prevent leakage
ems_first_response <- ems_first_response %>% select(-c(`Call Final Disposition`,
                                                       `Priority`,
                                                       `Final Priority`))
# Drop other location columns that are redundant and have correlation
ems_first_response <- ems_first_response %>% select(-c(`City`,
                                                       `Address`,
                                                       `Zipcode of Incident`))

# Drop Watch Date, which is not relevant for response time since its shift related
ems_first_response <- ems_first_response %>% select(-`Watch Date`)

# See what Unit Types remain
print(unique(ems_first_response$`Unit Type`))

# See row count by Unit Types
ems_first_response %>% group_by(`Unit Type`) %>% summarize(count = n())

# Filter out Chief Unit Type, not ALS or BLS
ems_first_response <- ems_first_response %>% filter(`Unit Type` != 'CHIEF')

# Filter out Investigation Unit Type, not ALS or BLS and only 5 rows
ems_first_response <- ems_first_response %>% filter(`Unit Type` != 'INVESTIGATION')

#Filter out non-ALS Support Unit Type, since they are not BLS
ems_first_response$remove_support <- ifelse(ems_first_response$`Unit Type` == 'SUPPORT' &
                                         ems_first_response$`ALS Unit` == FALSE, 1, 0)
ems_first_response <- ems_first_response %>% filter(`remove_support` == 0)
ems_first_response <- ems_first_response %>% select(-`remove_support`)

# Filter out non-ALS CP Unit Type, since they are not BLS
ems_first_response$remove_cp <- ifelse(ems_first_response$`Unit Type` == 'CP' & 
                                         ems_first_response$`ALS Unit` == FALSE, 1, 0)
ems_first_response <- ems_first_response %>% filter(`remove_cp` == 0)
ems_first_response <- ems_first_response %>% select(-`remove_cp`)

# Create BLS indicator
ems_first_response$`BLS Unit` <- ifelse(ems_first_response$`ALS Unit` == TRUE, FALSE, TRUE)

# Correlation plot
num_df <- ems_first_response %>% select(where(is.numeric))
corr_matrix <- cor(num_df, use="complete.obs")
corrplot(corr_matrix)

# Remove Call Number since its highly correlated to Incident Number
ems_first_response <- ems_first_response %>% select(-`Call Number`)
# Remove redundant column
ems_first_response <- ems_first_response %>% select(-`Call Type`)
# Remove unneeded column
ems_first_response <- ems_first_response %>% select(-`RowID`)

############## Formatting Date Types ##############
# Cast Call Date to date type
ems_first_response <- ems_first_response %>% mutate(`Call Date` = mdy(`Call Date`))

# Cast other dates to date time type
ems_first_response <- ems_first_response %>% mutate(`Received DtTm` = ymd_hms(`Received DtTm`),
                                                    `Entry DtTm` = ymd_hms(`Entry DtTm`),
                                                    `Dispatch DtTm` = ymd_hms(`Dispatch DtTm`),
                                                    `Response DtTm` = ymd_hms(`Response DtTm`),
                                                    `On Scene DtTm` = ymd_hms(`On Scene DtTm`))


############## Create Predictor Variable ##############
# Create Response Time column 
ems_first_response$`Response Time` <- ems_first_response$`On Scene DtTm` - ems_first_response$`Dispatch DtTm`

# Convert Response Time to numeric
ems_first_response$`Response Time` <- as.numeric(ems_first_response$`Response Time`, units = "secs")

# Filter out rows where response time is negative
ems_first_response <- ems_first_response %>%
  filter(`Response Time` > 0)

############## Outlier Detection ##############
ems_df <- ems_first_response
boxplot(ems_df$`Response Time`)
hist(ems_df$`Response Time`, breaks = 50,
     main = "Before: Skewness of Response Time",
     xlab = "Response Time (secs)")

# Extreme right skew, capping at 99.9th percentile
cap <- quantile(ems_df$`Response Time`, 0.999)
print(cap)
ems_df$`Response Time` <- pmin(ems_df$`Response Time`, cap)

boxplot(ems_df$`Response Time`)
hist(ems_df$`Response Time`, breaks = 50,
     main = "After: Skewness of Response Time",
     xlab = "Response Time (secs)")


############## Categorical Data ##############
# Convert categorical columns to factors
ems_df$`Battalion` <- as.factor(ems_df$`Battalion`)
ems_df$`Original Priority` <- as.factor(ems_df$`Original Priority`)
ems_df$`ALS Unit` <- as.factor(ems_df$`ALS Unit`)
ems_df$`Call Type Group` <- as.factor(ems_df$`Call Type Group`)
ems_df$`Unit Type` <- as.factor(ems_df$`Unit Type`)
ems_df$`Unit sequence in call dispatch` <- as.factor(ems_df$`Unit sequence in call dispatch`)
ems_df$`Fire Prevention District` <- as.factor(ems_df$`Fire Prevention District`)
ems_df$`Supervisor District` <- as.factor(ems_df$`Supervisor District`)
ems_df$`Patient Transport Vehicle` <- as.factor(ems_df$`Patient Transport Vehicle`)
ems_df$`BLS Unit` <- as.factor(ems_df$`BLS Unit`)
ems_df$`Unit ID` <- as.factor(ems_df$`Unit ID`)
ems_df$`Incident Number` <- as.factor(ems_df$`Incident Number`)
ems_df$`Station Area` <- as.factor(ems_df$`Station Area`)
ems_df$`Box` <- as.factor(ems_df$`Box`)
ems_df$`Neighborhoods - Analysis Boundaries` <- as.factor(ems_df$`Neighborhooods - Analysis Boundaries`)

# Convert character point coordinates to latitude and longitude numeric coordinates
ems_df$coords_only <- gsub("POINT \\(|\\)", "", ems_df$case_location)
ems_df$coords_matrix <-do.call(rbind, strsplit(ems_df$coords_only, " "))
ems_df$longitude <- as.numeric(ems_df$coords_matrix[, 1])
ems_df$latitude <- as.numeric(ems_df$coords_matrix[, 2])
ems_df <- ems_df %>% select(-c(coords_matrix, coords_only, case_location, `Neighborhooods - Analysis Boundaries`))
# In XGBoost, set the parameters for enable_categorical = TRUE

############## Additional Transformations ##############
# Add COVID indicator
ems_df$covid_ind <- ifelse(year(ems_df$`Call Date`) %in% c(2020,2021), TRUE, FALSE )
ems_df$covid_ind <- as.factor(ems_df$covid_ind)

# Final NA count
ems_data_blanks <- ems_df %>%
  summarise(across(everything(), ~sum(is.na(.))))
print(ems_data_blanks)
# No NAs


####################################################################################################################################################
############## Exploratory Data Analysis ###########################################################################################################
####################################################################################################################################################

############## Feature Creation ##############
df <- ems_df
# Convert Response Time to minutes for interpretability
df$`Response Time` <- df$`Response Time`/60

df <- df %>% 
  mutate(
    dispatch_hour = hour(`Dispatch DtTm`),
    dispatch_weekday = wday(`Dispatch DtTm`),
    dispatch_month = month(`Dispatch DtTm`),
    dispatch_is_weekend = ifelse(dispatch_weekday %in% c(7, 0), 1, 0),
    dispatch_year = year(`Dispatch DtTm`),
    dispatch_day = day(`Dispatch DtTm`)
  )
df$rush_hour <- case_when(
  df$dispatch_hour >= 6 & df$dispatch_hour <= 10 ~ TRUE,
  df$dispatch_hour >= 15 & df$dispatch_hour <= 19 ~ TRUE,
  TRUE ~ FALSE
)

df$dispatch_weekday <- dplyr::recode(df$dispatch_weekday,
                                     "1" = "Sunday",
                                     "2" = "Monday",
                                     "3" = "Tuesday",
                                     "4" = "Wednesday",
                                     "5" = "Thursday",
                                     "6" = "Friday",
                                     "7" = "Saturday")

df$dispatch_month <- dplyr::recode(df$dispatch_month, 
                                   "1" = "January",
                                   "2" = "February",
                                   "3" = "March",
                                   "4" = "April",
                                   "5" = "May",
                                   "6" = "June",
                                   "7" = "July",
                                   "8" = "August",
                                   "9" = "September",
                                   "10" = "October",
                                   "11" = "November",
                                   "12" = "December")

# Make new columns factors
df$dispatch_hour <- as.factor(df$dispatch_hour)
df$rush_hour <- as.factor(df$rush_hour)
df$dispatch_weekday <- as.factor(df$dispatch_weekday)
df$dispatch_weekday <- factor(df$dispatch_weekday, levels = c("Monday", "Tuesday",
                                                              "Wednesday", "Thursday", 
                                                              "Friday", "Saturday", "Sunday"))
df$dispatch_month <- as.factor(df$dispatch_month)
df$dispatch_month <- factor(df$dispatch_month, levels = c("January", "February", "March",
                                                          "April", "May", "June", "July",
                                                          "August","September","October",
                                                          "November","December"))
df$dispatch_is_weekend <- as.factor(df$dispatch_is_weekend)
df$dispatch_year <- as.factor(df$dispatch_year)
df$dispatch_day <- as.factor(df$dispatch_day)

# Temporal features for Dispatch Date created because response times vary
# by time of day, traffic patterns, and staffing shifts

# Call volume created because high call volume can increase response times
df <- df %>%
  group_by(dispatch_year, dispatch_month, dispatch_day, dispatch_hour) %>%
  mutate(call_volume = n()) %>%
  ungroup()
df$call_volume <- as.numeric(df$call_volume)

# Create call processing time
df$call_processing_time <- as.numeric(
  difftime(df$`Dispatch DtTm`, df$`Received DtTm`, units = "secs")
)
df$call_processing_time <- df$call_processing_time/60
# Then drop dates
df <- df %>% select(-c(`Dispatch DtTm`, `Received DtTm`))

# Combine Unit Types into larger groups
df %>% group_by(`Unit Type`) %>% summarize(count = n())
df$unit_type_group <- case_when(
  df$`Unit Type` %in% c("BLS","MEDIC") ~ "life support",
  df$`Unit Type` %in% c("CP","SUPPORT") ~ "support",
  df$`Unit Type` %in% c("ENGINE", "TRUCK") ~ "fire response",
  df$`Unit Type` %in% c("RESCUE CAPTAIN", "RESCUE SQUAD") ~ "rescue",
  df$`Unit Type` %in% c("PRIVATE") ~ "private",
  TRUE ~ "other"
)
df %>% group_by(unit_type_group) %>% summarize(count = n())
# Drop Unit Type
df <- df %>% select(-`Unit Type`)
df$unit_type_group <- as.factor(df$unit_type_group)

# Combine ALS and BLS
df$life_support <- ifelse(df$`ALS Unit` == TRUE, "ALS", "BLS")
df <- df %>% select(-c(`ALS Unit`, `BLS Unit`))
df$life_support <- as.factor(df$life_support)

# Combine priority groups
df %>% group_by(`Original Priority`) %>% summarize(count = n())
df$priority_group <- case_when(
  df$`Original Priority` %in% c("3","E") ~ "life threatening emergency",
  df$`Original Priority` %in% c("C") ~ "potentially life threatening emergency",
  df$`Original Priority` %in% c("2", "B") ~ "non-emergency mid priority",
  df$`Original Priority` %in% c("1", "A") ~ "non-emergency low priority",
  TRUE ~ "other"
)
df %>% group_by(priority_group) %>% summarize(count = n())
df <- df %>% select(-`Original Priority`)
df$priority_group <- as.factor(df$priority_group)
df$priority_group <- factor(df$priority_group, levels = c("life threatening emergency", 
                                                          "potentially life threatening emergency",
                                                          "non-emergency mid priority",
                                                          "non-emergency low priority",
                                                          "other"))

############## Statistical Analysis ##############
mean_response = mean(df$`Response Time`, na.rm = TRUE)
median_response = median(df$`Response Time`, na.rm = TRUE)
min_response = min(df$`Response Time`, na.rm = TRUE)
max_response = max(df$`Response Time`, na.rm = TRUE)
sd_response = sd(df$`Response Time`, na.rm = TRUE)

cat(paste(" Mean: ", mean_response, "\n",
          "Median: ", median_response, "\n",
          "Min: ", min_response, "\n",
          "Max: ", max_response, "\n",
          "Standard Deviation: ", sd_response))

# Standard deviation of 6.37 minutes indicates high variability of response time

response_by_priority <- df %>% 
  group_by(priority_group) %>% 
  summarise(mean(`Response Time`))
print(response_by_priority)

# Highest level emergencies typically have an average response time of 4.3 mins
# potentially life threatening emergency response times drops significantly 
# to an average of 9.4 mins

t.test(`Response Time` ~ covid_ind, data=df)
# Very low p-value means statistically significant difference in response times
# between COVID and post-COVID periods means there was an operational impact
df <- df %>% rename(response_time = `Response Time`)
anova_result <- aov(response_time ~ priority_group, data=df)
summary(anova_result)
# Very low p-value means statistically significant difference in response times between priority levels
# High F value indicates the group differences are real rather than chance

tukey_result <- TukeyHSD(anova_result)
print(tukey_result)
# Convert to data frame for visualization
tukey_df <- as.data.frame(tukey_result$priority_group)
tukey_df$comparison <- rownames(tukey_df)
# Filter out the insignificant rows
tukey_df <- tukey_df %>% filter(`p adj` < 0.05)

ggplot(tukey_df, aes(x = comparison, y = diff)) +
  geom_errorbar(aes(ymin = lwr, ymax = upr, color = `p adj` < 0.05), width = 0.2) +
  geom_point() + 
  geom_hline(yintercept = 0, color = "red") +
  coord_flip() +
  theme(legend.position = "none") +
  labs(title = "Tukey HSD Comparison")
# Most categories are significantly different

quantile(df$response_time, probs=c(.5, .75, .9, .95, .99))
# 90% of incidents have a response time within 17.3 mins

############ Dimensionality Reduction ############
# Check correlation of variables
cor(df$response_time, df$call_volume)
cor(df$response_time, df$call_processing_time)
cor(df$call_volume, df$call_processing_time)
# Low correlation 

response_model <- lm(response_time ~ priority_group + call_volume + covid_ind, data=df)
vif(response_model)
# Low correlation

response_model <- lm(response_time ~ Battalion + `Fire Prevention District` + `Supervisor District` + `Station Area`, data=df) 
vif(response_model)
alias(response_model)
# Battalion, Station Area, Fire Prevention District, Supervisor District are perfect or high correlations
# Keep Station Area as predictor and remove others
df <- df %>% select(-c(Battalion, `Fire Prevention District`, `Supervisor District`))

response_model <- lm(response_time ~ `Neighborhoods - Analysis Boundaries` + longitude + latitude, data=df) 
vif(response_model)
# Remove box and keep neighborhood for higher interpretability
df <- df %>% select(-c(Box))

# Remove unneeded date columns
df <- df %>% select(-c(`On Scene DtTm`, `Response DtTm`))

response_model <- lm(response_time ~ life_support + unit_type_group + `Call Type Group` + 
                       + `Patient Transport Vehicle`, data=df) 
vif(response_model)
# Low correlation

# Rename columns
df <- df %>% rename(incident_number = `Incident Number`)
df <- df %>% rename(call_date = `Call Date`)
df <- df %>% rename(entry_date = `Entry DtTm`)
df <- df %>% rename(station_area = `Station Area`)
df <- df %>% rename(call_type_group = `Call Type Group`)
df <- df %>% rename(patient_transport_vehicle = `Patient Transport Vehicle`)
df <- df %>% rename(neighborhood = `Neighborhoods - Analysis Boundaries`)
df$sequence_in_dispatch <- df$`Unit sequence in call dispatch`
df <- df %>% select(-`Unit sequence in call dispatch`)
df <- df %>% rename(unit_id = `Unit ID`)

response_model <- lm(response_time ~ dispatch_hour + dispatch_weekday + dispatch_month +
                       call_processing_time + priority_group + station_area + call_volume + 
                       life_support + neighborhood + covid_ind + unit_type_group + 
                       patient_transport_vehicle + call_type_group, data=df) 
vif(response_model)
# Station area and neighborhood have high correlation, but that is because station area response should be based on closest neighborhood

#### Frequency analysis ###
# Frequency by time 
table(df$dispatch_hour) 
table(df$dispatch_weekday) 
table(df$dispatch_month) 

# Use for visualizations later
prop_dispatch_hour <- as.data.frame(prop.table(table(df$dispatch_hour)))
prop_dispatch_weekday <- as.data.frame(prop.table(table(df$dispatch_weekday)))
prop_dispatch_month <- as.data.frame(prop.table(table(df$dispatch_month)))

# Rename columns
colnames(prop_dispatch_hour) <- c("Hour of Day", "Proportion")
colnames(prop_dispatch_weekday) <- c("Day of Week", "Proportion")
colnames(prop_dispatch_month) <- c("Month", "Proportion")

# Frequency by Neighborhoods
table(df$neighborhood)
prop_dispatch_neighborhood <- as.data.frame(prop.table(table(df$neighborhood)))
colnames(prop_dispatch_neighborhood) <- c("Neighborhood", "Proportion")

# Frequency by Station Area
table(df$station_area)
prop_dispatch_station_area <- as.data.frame(prop.table(table(df$station_area)))
colnames(prop_dispatch_station_area) <- c("Station Area", "Proportion")

# Frequency by Priority
table(df$priority_group)
prop_dispatch_priority <- as.data.frame(prop.table(table(df$priority_group)))
colnames(prop_dispatch_priority) <- c("Priority", "Proportion")

#######################################################################################################
############## Visualizations #########################################################################
#######################################################################################################

ggplot(prop_dispatch_hour, aes(x = `Hour of Day`, y = Proportion)) +
  geom_col() +
  scale_y_continuous(labels = scales::percent) + 
  labs(title = "Proportion of Dispatch by Hour")
# Not as many calls at night, most calls around 11 am - 1 pm midday

ggplot(prop_dispatch_weekday, aes(x = `Day of Week`, y = Proportion)) +
  geom_col() +
  scale_y_continuous(labels = scales::percent) + 
  labs(title = "Proportion of Dispatch by Day of Week")
# Not as many calls on Sunday, most calls on Friday

ggplot(prop_dispatch_month, aes(x = Month, y = Proportion)) +
  geom_col() +
  scale_y_continuous(labels = scales::percent) + 
  theme(axis.text.x = element_text(angle = 90, vjust = 0.5, hjust = 1)) +
  labs(title = "Proportion of Dispatch by Month")
# Most calls in January

ggplot(prop_dispatch_neighborhood, aes(x = reorder(Neighborhood, -Proportion), y = Proportion)) +
  geom_col() +
  scale_y_continuous(labels = scales::percent) + 
  theme(axis.text.x = element_text(angle = 90, vjust = 0.5, hjust = 1)) +
  labs(title = "Proportion of Dispatch by Neighborhood",
       x = "Neighborhood")
# Most calls in the Tenderloin neighborhood, then South of Market and Mission

ggplot(prop_dispatch_station_area, aes(x = reorder(`Station Area`, -Proportion), y = Proportion)) +
  geom_col() +
  scale_y_continuous(labels = scales::percent) + 
  labs(title = "Proportion of Dispatch by Station Area",
        x = "Station Area")
# Most calls in Station Areas 03, 01, 36

ggplot(prop_dispatch_priority, aes(x = Priority, y = Proportion)) +
  geom_col() +
  scale_y_continuous(labels = scales::percent) + 
  theme(axis.text.x = element_text(angle = 90, vjust = 0.5, hjust = 1)) +
  labs(title = "Proportion of Dispatch by Priority")
# Most calls are life threatening emergencies, then non emergency mid priority

### Average Response Times ###########################################################
# Look at average response time by hour
response_by_hour <- df %>%
  group_by(dispatch_hour) %>%
  summarise(mean(response_time))
colnames(response_by_hour) <- c("Hour of Day", "Average Response Time")

# Look at average response time by day
response_by_day <- df %>%
  group_by(dispatch_weekday) %>%
  summarise(mean(response_time))
colnames(response_by_day) <- c("Day of Week", "Average Response Time")

# Look at average response time by month
response_by_month <- df %>%
  group_by(dispatch_month) %>%
  summarise(mean(response_time))
colnames(response_by_month) <- c("Month", "Average Response Time")

# Look at average response time by Neighborhood
response_by_neighborhood <- df %>%
  group_by(neighborhood) %>%
  summarise(mean(response_time))
colnames(response_by_neighborhood) <- c("Neighborhood", "Average Response Time")

# Look at average response time by Station Area
response_by_station_area <- df %>%
  group_by(station_area) %>%
  summarise(mean(response_time))
colnames(response_by_station_area) <- c("Station Area", "Average Response Time")

# Look at average response time by priority
response_by_priority <- df %>%
  group_by(priority_group) %>%
  summarise(mean(response_time))
colnames(response_by_priority) <- c("Priority", "Average Response Time")

# Look at average response time by call volume
response_by_call_volume <- df %>%
  group_by(call_volume) %>%
  summarise(mean(response_time))
colnames(response_by_call_volume) <- c("Call Volume", "Average Response Time")

# Look at average response time by life support
response_by_life_support <- df %>%
  group_by(life_support) %>%
  summarise(mean(response_time))
colnames(response_by_life_support) <- c("Life Support", "Average Response Time")

# Look at average response time by COVID ind
response_by_covid <- df %>%
  group_by(covid_ind) %>%
  summarise(mean(response_time))
colnames(response_by_covid) <- c("COVID Ind", "Average Response Time")

# Look at average response time by unit type group
response_by_unit_type_group <- df %>%
  group_by(unit_type_group) %>%
  summarise(mean(response_time))
colnames(response_by_unit_type_group) <- c("Unit Type", "Average Response Time")

# Look at average response time by patient transport vehicle
response_by_transport_vehicle <- df %>%
  group_by(patient_transport_vehicle) %>%
  summarise(mean(response_time))
colnames(response_by_transport_vehicle) <- c("Patient Transport Vehicle", "Average Response Time")

# Look at average response time by call type group
response_by_call_type_group <- df %>%
  group_by(call_type_group) %>%
  summarise(mean(response_time))
colnames(response_by_call_type_group) <- c("Call Type", "Average Response Time")

### Charts ###########
ggplot(response_by_hour, aes(x = `Hour of Day`, y = `Average Response Time`)) +
  geom_col() +
  labs(title = "Average Response Time by Dispatch Hour")

ggplot(response_by_day, aes(x = `Day of Week`, y = `Average Response Time`)) +
  geom_col() +
  labs(title = "Average Response Time by Dispatch Day")

ggplot(response_by_month, aes(x = Month, y = `Average Response Time`)) +
  geom_col() +
  theme(axis.text.x = element_text(angle = 90, vjust = 0.5, hjust = 1)) +
  labs(title = "Average Response Time by Dispatch Month")

ggplot(response_by_station_area, aes(x = reorder(`Station Area`, -`Average Response Time`), y = `Average Response Time`)) +
  geom_col() +
  theme(axis.text.x = element_text(angle = 90, vjust = 0.5, hjust = 1)) +
  labs(title = "Average Response Time by Station Area",
       x = "Station Area")

ggplot(response_by_neighborhood, aes(x = reorder(Neighborhood, -`Average Response Time`), y = `Average Response Time`)) +
  geom_col() +
  theme(axis.text.x = element_text(angle = 90, vjust = 0.5, hjust = 1)) +
  labs(title = "Average Response Time by Neighborhood",
       x = "Neighborhood")

ggplot(response_by_priority, aes(x = reorder(Priority, -`Average Response Time`), y = `Average Response Time`)) +
  geom_col() +
  theme(axis.text.x = element_text(angle = 90, vjust = 0.5, hjust = 1)) +
  labs(title = "Average Response Time by Priority",
       x = "Priority")
# Response time by priority is as expected, except mid priority has longer response time than low priority

ggplot(response_by_call_volume, aes(x = `Call Volume`, y = `Average Response Time`)) +
  geom_col() +
  labs(title = "Average Response Time by Call Volume",
       x = "Call Volume")
# As call volume increases, the average response time briefly increases, then decreases

ggplot(response_by_life_support, aes(x = `Life Support`, y = `Average Response Time`)) +
  geom_col() +
  labs(title = "Average Response Time by Life Support",
       x = "Life Support")
# ALS has shorter avg response time than BLS

ggplot(response_by_covid, aes(x = `COVID Ind`, y = `Average Response Time`)) +
  geom_col() +
  labs(title = "Average Response Time by COVID",
       x = "COVID Ind")
# COVID period actually had slightly shorter response times

ggplot(response_by_unit_type_group, aes(x = reorder(`Unit Type`, -`Average Response Time`), y = `Average Response Time`)) +
  geom_col() +
  labs(title = "Average Response Time by Unit Type",
       x = "Unit Type")
# Life support vehicles like medic and BLS, and private units, have higher average response times

ggplot(response_by_transport_vehicle, aes(x = `Patient Transport Vehicle`, y = `Average Response Time`)) +
  geom_col() +
  labs(title = "Average Response Time by Patient Transport Vehicle",
       x = "Patient Transport Vehicle")
# Patient Transport Vehicles have longer response times

ggplot(response_by_call_type_group, aes(x = reorder(`Call Type`, -`Average Response Time`), y = `Average Response Time`)) +
  geom_col() +
  theme(axis.text.x = element_text(angle = 90, vjust = 0.5, hjust = 1)) +
  labs(title = "Average Response Time by Call Type",
       x = "Call Type")


## Other Charts
ggplot(df, aes(x = priority_group, y = response_time)) +
  geom_boxplot() +
  theme(axis.text.x = element_text(angle = 90, vjust = 0.5, hjust = 1)) +
  labs(title = "Response Time by Priority",
       x = "Priority")

ggplot(df, aes(x = dispatch_hour, y = dispatch_weekday, fill = response_time)) +
  geom_tile() +
  scale_fill_gradient(low = "white", high = "darkblue") +
  theme_minimal() +
  coord_fixed() + 
  labs(title = "Response Times Throughout the Week",
       x = "Dispatch Hour",
       y = "Dispatch Weekday")
# Higher demand on Saturday at 4pm and Friday at 5pm

# Response Time Density
ggplot(df, aes(response_time)) +
  geom_density() +
  labs(
    title = "Response Time Density",
    x = "Response Time",
    y = "Density")


# Ridgeline
ggplot(df, aes(response_time, priority_group, fill = priority_group)) +
  geom_density_ridges() + 
  labs(
    title = "Response Time by Priority",
    x = "Response Time",
    y = "Priority")

#Scatter Plot
ggplot(df, aes(call_processing_time, response_time)) +
  geom_point(alpha = 0.3) +
  geom_smooth(method = "lm")

################################################################################################
################################### Model Building #############################################
################################################################################################
gc()

# Remove 1 row causing NA value
df <- df %>% filter(station_area != 'E2')

# Create features for station latitude and longitude
station_lookup <- data.frame(station_area = c("13", "01", "41",
                                              "21", "28", "36",
                                              "02", "38", "03",
                                              "04", "35", "29",
                                              "40", "32", "43",
                                              "16", "07", "11",
                                              "17", "10", "33",
                                              "25", "20", "05",
                                              "14", "24", "19",
                                              "42", "22", "08",
                                              "23", "12", "15",
                                              "06", "31", "09",
                                              "44", "26", "18",
                                              "34", "39", "51",
                                              "48", "37"),
  station_latitude = c(37.795704503012665, 37.78001080516332, 37.79367805830616,
                       37.77557410511435, 37.80287733100355, 37.7751610470048,
                       37.79744893245838, 37.7898912867632, 37.78698885823753, 
                       37.77299549441463, 37.790441226676386, 37.766508989559085,
                       37.74779706881816, 37.73673558873984, 37.716430884682936,
                       37.7987265706261, 37.7601796225812, 37.748845205243846,
                       37.727698472639304, 37.785672332177235, 37.71108665091058,
                       37.74682582659976, 37.751294117555005, 37.7806728044467,
                       37.779157909169996, 37.75327699347681, 37.72806227178142,
                       37.73179171865109, 37.764163229581435, 37.777294952033856,
                       37.761616909117535, 37.763623222880035, 37.723526086335184,
                       37.76726279008556, 37.780041366849375, 37.74546764847491,
                       37.71682108581408, 37.740451826238306, 37.75114483313394,
                       37.779596356226214, 37.740263858082194, 37.801744853478354,
                       37.82681738755219, 37.75756253608569),
  station_longitude = c(-122.40149663068654, -122.40446712317771, -122.41660748835815,
                        -122.44028164232837, -122.40934, -122.42125295767161,
                        -122.40999557301488, -122.42994817301489, -122.41943713068653, 
                        -122.38884900000001, -122.38851501772459, -122.40449138835815,
                        -122.4752682423283, -122.42124227301488, -122.43168229396746,
                        -122.43672294269207, -122.4152740149075, -122.42645365908707,
                        -122.38500040326697, -122.44654589715388, -122.45856588792451,
                        -122.38688358792287, -122.45619857443027, -122.43074546093644,
                        -122.48598088977229, -122.44113305065916, -122.47905063395352,
                        -122.40554341675947, -122.47371690326555, -122.39668751490682,
                        -122.50488039162386, -122.45266480326556, -122.45287077998358,
                        -122.43085363210109, -122.47082555723493, -122.40121455908731,
                        -122.40054051861082, -122.43335641675912, -122.49051648977343,
                        -122.50266307948735, -122.45874248977405, -122.4555280627862,
                        -122.36914618791953, -122.39919971675822))

df <- df %>%
  left_join(station_lookup, by = "station_area")

# Create feature for distance from station to incident
df$dist_to_station_m <- distHaversine(
  p1 = cbind(df$longitude, df$latitude),
  p2 = cbind(df$station_longitude, df$station_latitude))

# Log transform due to skewness
df$log_distance_to_station <- log1p(df$dist_to_station_m)
df <- df %>% select(-dist_to_station_m)

# Join changed type, change back to factor
df$station_area <- as.factor(df$station_area)

df <- df %>%
  mutate(
    # Was dispatch slow because the operations were overwhelmed?
    cpt_x_volume = call_processing_time * call_volume,
    # Create numerical score for priority severity
    priority_score = case_when(
      priority_group == "life threatening emergency" ~ 5,
      priority_group == "potentially life threatening" ~ 4,
      priority_group == "non-emergency mid priority" ~ 3,
      priority_group == "non-emergency low priority" ~ 2,
      TRUE ~ 1),
    # Was a high priority call dispatched slowly?
    priority_x_cpt = priority_score * call_processing_time)

df$multi_unit_flag <- ifelse(as.numeric(as.character(df$sequence_in_dispatch)) > 1, 1, 0)
df$multi_unit_flag <- as.factor(df$multi_unit_flag)


#### Data Splitting ####
# Time based split, keeping COVID as a feature
# 2020-2023 Training
# 2024 Validation
# 2025 - 2026 Test


# Set up data
set.seed(123)
exclude_cols <- c("incident_number", "call_date", "unit_id")

train_data <- df %>% filter(dispatch_year %in% c("2020","2021","2022","2023")) %>% 
  select(-all_of(exclude_cols))
original_train_data <- train_data
# Sampled train data for tuning, then use original train data on final model
train_data <- train_data %>%
  group_by(dispatch_year, call_type_group, priority_group) %>%
  slice_sample(prop = 0.3) %>%
  ungroup()

validation_data <- df %>% filter(dispatch_year == 2024)
validation_data <- validation_data %>% select(-all_of(exclude_cols))

test_data <- df %>% filter(dispatch_year %in% c("2025","2026"))
test_data <- test_data %>% select(-all_of(exclude_cols))
colSums(is.na(test_data)) # Make sure theres no NAs before model building

outer_folds <- createFolds(train_data$response_time, k = 5)
inner_folds <- trainControl(
  method = "cv",
  number = 3,
  verboseIter = TRUE
)

######################### Linear Regression Baseline Model ###########################

lm_model <- train(
  response_time ~ .,
  data = original_train_data,
  method = "lm",
  trControl = inner_folds,
  metric = "RMSE"
)
summary(lm_model)

# Evaluate lm model
lm_pred <- predict(lm_model, validation_data)
postResample(lm_pred, validation_data$response_time)

#RMSE        Rsquared        MAE 
#26.9681656  0.4531096       26.5558700 


######################### XGBoost Model ##############################################
gc()

xgb_grid <- expand.grid(
  nrounds = 400,
  max_depth = 6, 
  eta = 0.03, 
  gamma = 0.05, 
  colsample_bytree = c(0.8, 0.9), 
  min_child_weight = 3, 
  subsample = c(0.7, 0.8)
)

xgb_outer_results <- list()
xgb_best_params_per_fold <- list()

for(j in seq_along(outer_folds)){
  
  outer_train <- train_data[-outer_folds[[j]], ]
  outer_test  <- train_data[outer_folds[[j]], ]
  
  xgb_model <- train(
    response_time ~ .,
    data = outer_train,
    method = "xgbTree",
    trControl = inner_folds,
    tuneGrid = xgb_grid,
    metric = "RMSE"
  )
  
  # Save best hyperparameters each fold
  xgb_best_params_per_fold[[j]] <- xgb_model$bestTune
  
  # Save performance each fold
  preds <- predict(xgb_model, outer_test)
  xgb_outer_results[[j]] <- postResample(preds, outer_test$response_time)
  
  print("Best params: ")
  print(xgb_model$bestTune)
  print("Performance: ")
  print(xgb_outer_results[[j]])
  
}

# Results
xgb_params_df <- bind_rows(xgb_best_params_per_fold, .id = "Fold")
xgb_results_df <- do.call(rbind, xgb_outer_results) %>%
  as.data.frame() %>%
  mutate(Fold = as.character(seq_along(outer_folds)))

print("Hyperparameters Per Fold: ")
print(xgb_params_df)

print("Performance Per Fold: ")
print(xgb_results_df)

# Select fold with the lowest RMSE
xgb_best_fold_idx <- which.min(xgb_results_df$RMSE)
xgb_best_params   <- xgb_best_params_per_fold[[xgb_best_fold_idx]]

cat(sprintf("Best fold: %d (RMSE = %.4f)", 
            xgb_best_fold_idx, xgb_results_df$RMSE[xgb_best_fold_idx]))
print("Best hyperparameters:")
print(xgb_best_params)

# nrounds  max_depth  eta  gamma colsample_bytree min_child_weight subsample
#      400         6  0.03  0.05              0.8                3       0.8
# RMSE     Rsquared      MAE
# 4.361920 0.5099037 2.766653

# Final XGBoost model on full original training data
xgb_final <- train(
  response_time ~ .,
  data = original_train_data,
  method = "xgbTree",
  trControl = trainControl(method = "none", verboseIter = TRUE),
  tuneGrid = xgb_best_params,
  metric = "RMSE",
  verbosity = 0
)

# Evaluate on validation set (2024)
xgb_val_preds <- predict(xgb_final, newdata = validation_data %>% select(-response_time))
xgb_val_metrics <- postResample(xgb_val_preds, validation_data$response_time)
cat("Validation Set (2024):")
print(xgb_val_metrics)

#      RMSE  Rsquared       MAE 
# 4.4920746 0.5199024 2.8353531

# Evaluate on test set (2025+)
xgb_test_preds <- predict(xgb_final, newdata = test_data %>% select(-response_time))
xgb_test_metrics <- postResample(xgb_test_preds, test_data$response_time)
cat("Test Set (2025+):")
print(xgb_test_metrics)

# RMSE      Rsquared       MAE 
# 4.5845261 0.5011611 2.9241310 

# Validation and test being similar is good because it means the model generalizes well and isnt overfitting 
xgb_tolerance_summary <- function(actual, predicted, model_name) {
  errors <- abs(actual - predicted)
  data.frame(
    model = model_name,
    within_3_min = paste0(round(mean(errors <= 3) * 100, 1), "%"),
    within_5_min = paste0(round(mean(errors <= 5) * 100, 1), "%"),
    within_10_min = paste0(round(mean(errors <= 10) * 100, 1), "%")
  )
}

xgb_tolerance_summary(validation_data$response_time, xgb_val_preds, "XGBoost Validation")
xgb_tolerance_summary(test_data$response_time, xgb_test_preds, "XGBoost Test")
# Validation 68.7% within 3 mins, Test 67.4% within 3 mins

# See top important features
vip(xgb_final, num_features = 20) +
  labs(title = "XGBoost: Top 20 Variable Importances") +
  theme_minimal()
varImp(xgb_final)

# See lowest important features
lowest_importance <- vip::vi(xgb_final) %>% arrange(Importance)
print(lowest_importance, n =150)

shap_train <- model.matrix(
  response_time ~ . - 1,
  data = original_train_data
)

shap_train <- shap_train[, xgb_final$finalModel$feature_names, drop = FALSE]
shap_idx <- sample(seq_len(nrow(shap_train)), 2000)
shap_train_limit <- shap_train[shap_idx, , drop = FALSE]

## Interpret XGBoost model
shap_values <- shap.values(
  xgb_model = xgb_final$finalModel,
  X_train = shap_train_limit
)
top_features <- names(sort(shap_values$mean_shap_score, decreasing = TRUE))[1:15]
shap_score_top <- shap_values$shap_score[, ..top_features]
x_top <- shap_train_limit[, top_features, drop = FALSE]

shap_long_top <- shap.prep(
  shap_contrib = shap_score_top,
  X_train = x_top
)

shap.plot.summary(shap_long_top) # High values mean increase in response time

# Look at residuals
error_df <- validation_data %>%
  mutate(
    prediction = xgb_val_preds,
    error = prediction - response_time,
    abs_error = abs(error))

priority_score_error <- error_df %>%
  group_by(priority_score) %>%
  summarise(avg_abs_error = mean(abs_error), .groups = "drop") %>%
  mutate(
    feature = "priority_score",
    value = as.character(priority_score)
  ) %>% select(feature, value, avg_abs_error)

unit_type_group_error <- error_df %>%
  group_by(unit_type_group) %>%
  summarise(avg_abs_error = mean(abs_error), .groups = "drop") %>%
  mutate(
    feature = "unit_type_group",
    value = as.character(unit_type_group)
  ) %>% select(feature, value, avg_abs_error)

call_type_group_error <- error_df %>%
  group_by(call_type_group) %>%
  summarise(avg_abs_error = mean(abs_error), .groups = "drop") %>%
  mutate(
    feature = "call_type_group",
    value = as.character(call_type_group)
  ) %>% select(feature, value, avg_abs_error)

error_df <- bind_rows(priority_score_error, unit_type_group_error, call_type_group_error)
print(error_df)

ggplot(error_df, 
       aes(x = avg_abs_error, 
           y = reorder(value, avg_abs_error),
           fill = avg_abs_error)) + 
  geom_col() +
  facet_wrap(~ feature, scales = "free_y") +
  scale_fill_gradient(
    low = "#81CBDE",
    high = "#D67F74") +
  labs(
    title = "Average Error by Feature", 
    x = "Average Absolute Error",
    y = "Feature",
    fill = "Avg Error"
  ) + theme_minimal()


######################### Random Forest Model ##############################################
gc()

#### Testing manual tune using ranger before caret due to high computation requirements in caret ####
mtry_vals <- c(7, 9, 11)
node_vals <- c(10, 15)
ncol(df) - length(exclude_cols) - 1

manual_results <- expand.grid(mtry = mtry_vals, min_node_size = node_vals)
manual_results$mse <- NA
manual_results$rmse <- NA

for (i in 1:nrow(manual_results)) {
  rf_test_model <- ranger(
    response_time ~ .,
    data = original_train_data,
    num.trees = 350,
    mtry = manual_results$mtry[i],
    min.node.size = manual_results$min_node_size[i],
    importance = "permutation"
    )
  
  manual_results$mse[i] <- rf_test_model$prediction.error
  manual_results$rmse[i] <- sqrt(manual_results$mse[i])
}

ggplot(manual_results, aes(x = mtry, y = rmse, color = factor(min_node_size))) +
  geom_line() +
  geom_point() +
  labs(title = "RMSE vs mtry and min.node.size", 
       x = "mtry", y = "RMSE", 
       color = "min.node.size")

print(manual_results)
# The results show that mtry = 7 and min node size = 15 is the best, so do cross validation around these values

#### Set up grid search for rf cross validation ####
rf_grid <- expand.grid(
  mtry = c(5, 7),
  splitrule = "variance",
  min.node.size = 15
)

rf_outer_results <- list()
rf_best_params_per_fold <- list()

cat("Start Time: ", format(Sys.time(), "%H:%M:%S"))
for(j in seq_along(outer_folds)){
  
  outer_train <- train_data[-outer_folds[[j]], ]
  outer_test  <- train_data[outer_folds[[j]], ]
  
  rf_model <- train(
    response_time ~ .,
    data = outer_train,
    method = "ranger",
    trControl = inner_folds,
    tuneGrid = rf_grid,
    num.trees = 350,
    metric = "RMSE",
    importance = "permutation"
  )
  
  # Save best hyperparameters each fold
  rf_best_params_per_fold[[j]] <- rf_model$bestTune
  
  # Save performance each fold
  preds <- predict(rf_model, outer_test)
  rf_outer_results[[j]] <- postResample(preds, outer_test$response_time)
  
  cat("Fold ", j)
  print("Best params: ")
  print(rf_model$bestTune)
  print("Performance: ")
  print(rf_outer_results[[j]])
  
}
cat("End Time: ", format(Sys.time(), "%H:%M:%S"))

# Results
rf_params_df <- bind_rows(rf_best_params_per_fold, .id = "Fold")
rf_results_df <- do.call(rbind, rf_outer_results) %>%
  as.data.frame() %>%
  mutate(Fold = as.character(seq_along(outer_folds)))

print("Hyperparameters Per Fold: ")
print(rf_params_df)

print("Performance Per Fold: ")
print(rf_results_df)

# Select fold with the lowest RMSE
rf_best_fold_idx <- which.min(rf_results_df$RMSE)
rf_best_params <- rf_best_params_per_fold[[rf_best_fold_idx]]

cat(sprintf("Best fold: %d (RMSE = %.4f)", 
            rf_best_fold_idx, rf_results_df$RMSE[rf_best_fold_idx]))
print("Best hyperparameters:")
print(rf_best_params)
# Training Set:
# Fold 3
# mtry = 7, splitrule variance, min node size = 15
# RMSE 4.476199, R squared 0.4881642, MAE 2.887742

# Show all performance metrics by fold
rf_all_results <- rf_results_df %>%
  pivot_longer(
    cols = c(RMSE, Rsquared, MAE),
    names_to = "Metric",
    values_to = "Value")

ggplot(rf_all_results, aes(x = Fold, y = Value, group = Metric)) +
  geom_line() +
  geom_point(size = 2) +
  facet_wrap(~ Metric, scales = "free_y") +
  labs(title = "Random Forest Performance by Outer Fold", 
       x = "Outer Fold", y = "Value") + theme_minimal()

# Best hyperparameters by fold
rf_params_df$Fold <- factor(rf_params_df$Fold)

ggplot(rf_params_df, aes(x = Fold, y = mtry)) + #, group = 1
  geom_line() +
  geom_point(size = 3) +
  labs(title = "Best mtry Selected in Each Outer Fold",
       x = "Outer Fold", y = "Best mtry") + theme_minimal()

# Final model using best hyperparameters
rf_final <- train(
  response_time ~ .,
  data = original_train_data,
  method = "ranger",
  trControl = trainControl(method = "none", verboseIter = TRUE),
  tuneGrid = rf_best_params, 
  num.trees = 350,
  metric = "RMSE",
  importance = "permutation"
  
)

# Evaluate on validation set
rf_val_preds <- predict(rf_final, newdata = validation_data %>% select(-response_time))
rf_val_metrics <- postResample(rf_val_preds, validation_data$response_time)
cat("Validation Set (2024):")
print(rf_val_metrics)
#    RMSE Rsquared      MAE 
#4.5678103 0.5075699 2.9456523 

# Evaluate on test set
rf_test_preds <- predict(rf_final, newdata = test_data %>% select(-response_time))
rf_test_metrics <- postResample(rf_test_preds, test_data$response_time)
cat("Test Set (2025+):")
print(rf_test_metrics)
# RMSE      Rsquared       MAE 
#4.6535449 0.4883372 3.0172787 

# Validation and test being similar is good because it means the model generalizes well and isnt overfitting 
rf_tolerance_summary <- function(actual, predicted, model_name) {
  errors <- abs(actual - predicted)
  data.frame(
    model = model_name,
    within_3_min = paste0(round(mean(errors <= 3) * 100, 1), "%"),
    within_5_min = paste0(round(mean(errors <= 5) * 100, 1), "%"), 
    within_10_min = paste0(round(mean(errors <= 10) * 100, 1), "%")
  )
}

rf_tolerance_summary(validation_data$response_time, rf_val_preds, "Random Forest Validation")
rf_tolerance_summary(test_data$response_time, rf_test_preds, "Random Forest Test")
# Validation 66.9% within 3 mins, Test 65.8% within 3 mins
# Validation 81.7% within 5 mins, Test 80.9% within 5 mins
# Validation 95.8% within 10 mins, Test 95.6% within 10 mins




######################### Final analysis to measure against project objectives ########################
# See top important features
vip(rf_final, num_features = 25) +
  labs(title = "Random Forest: Top 25 Variable Importances") +
  theme_minimal()
varImp(rf_final)

# See lowest important features
lowest_importance <- vip::vi(rf_final) %>% arrange(Importance)
print(lowest_importance, n =150)

# Average response time overall is 8.18 minutes
summary(df) 

# Number of rows for each category
df %>% count(priority_group, call_type_group)

# Average response time by priority_group
df %>% group_by(priority_group) %>% summarise(avg_response = mean(response_time))

#  priority_group                         avg_response
#1 life threatening emergency                     4.34
#2 potentially life threatening emergency         9.40
#3 non-emergency mid priority                     12.0 
#4 non-emergency low priority                     10.6 
#5 other                                          10.3

#Average response time by patient_transport_vehicle
df %>% group_by(patient_transport_vehicle) %>% summarise(avg_response = mean(response_time))

#  patient_transport_vehicle   avg_response
#1 FALSE                               6.21
#2 TRUE                                11.1 

# EMSA Emergency Calls:
# avg response where priority_group = life threatening emergency, potentially life threatening emergency, and patient_transport_vehicle = TRUE
df %>% 
  filter(priority_group %in% c("life threatening emergency", "potentially life threatening emergency"),
         patient_transport_vehicle == TRUE) %>% 
  summarise(avg_response = mean(response_time))
# Average Response Time: 6.13 minutes

# 90% within 10 mins?
df %>%
  filter(priority_group %in% c("life threatening emergency", "potentially life threatening emergency"),
         patient_transport_vehicle == TRUE) %>% 
  summarise(pct_under_10_mins = mean(response_time <= 10))
# % Response within 10 minutes: 86.1%

# EMSA Non-Emergency Calls:
# avg response where priority_group = non-emergency mid priority, non-emergency low priority, and patient_transport_vehicle = TRUE
df %>%
  filter(priority_group %in% c("non-emergency mid priority", "non-emergency low priority", "other"),
         patient_transport_vehicle == TRUE) %>% 
  summarise(avg_response = mean(response_time))
# Average Response Time: 13 minutes

# 90% within 20 mins?
df %>%
  filter(priority_group %in% c("non-emergency mid priority", "non-emergency low priority", "other"),
         patient_transport_vehicle == TRUE) %>% 
  summarise(pct_under_20_mins = mean(response_time <= 20))
# % Response within 20 minutes: 86.9%

# EMSA BLS:
# life_support = BLS and life_support = ALS
#Average response time by life_support
df %>% group_by(life_support) %>% summarise(avg_response = mean(response_time))

# life_support  avg_response
#1 ALS                  7.92
#2 BLS                  9.02

df %>%
  filter(life_support %in% c("BLS"),
         patient_transport_vehicle == TRUE) %>% 
  summarise(pct_under_4.5_mins = mean(response_time <= 4.5))
# BLS under 4.5 mins: 13.2%


df %>%
  filter(
    life_support %in% c("ALS"),
    patient_transport_vehicle == TRUE) %>% 
  summarise(pct_under_7_mins = mean(response_time <= 7))
# ALS under 7 mins: 34.7%

# Response time by the patient transport vehicle
df %>% group_by(patient_transport_vehicle) %>% summarise(avg_response = mean(response_time))
# Response time by the neighborhood
print(n = 50, df %>% group_by(neighborhood) %>% summarise(avg_response = mean(response_time)))
